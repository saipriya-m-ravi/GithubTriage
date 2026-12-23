"""Slice 7 module 11: redeliver webhooks that never got through."""

from datetime import UTC, datetime

import httpx
import pytest

from githubtriage import redelivery
from githubtriage.cli import main
from githubtriage.github_client import GitHubClient
from githubtriage.redelivery import find_lost, redeliver_lost

NOW = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)


def attempt(id, guid, when, status, event="issues", action="opened"):
    return {
        "id": id,
        "guid": guid,
        "delivered_at": when,
        "status_code": status,
        "event": event,
        "action": action,
    }


# Newest first, as GitHub lists them.
LOG = [
    attempt(6, "g-retried", "2026-12-23T11:00:00Z", 202),  # retry got through
    attempt(5, "g-lost", "2026-12-23T10:30:00Z", 503),  # queue down, twice
    attempt(4, "g-down", "2026-12-23T10:00:00Z", 0),  # server unreachable
    attempt(3, "g-lost", "2026-12-23T09:30:00Z", 503),
    attempt(2, "g-retried", "2026-12-23T09:00:00Z", 503),
    attempt(1, "g-old", "2026-12-20T09:00:00Z", 503),  # outside the window
]


class FakeDeliveryLog:
    def __init__(self, log):
        self.log, self.redelivered = log, []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/app/hook/deliveries":
            return httpx.Response(200, json=self.log)
        if request.method == "POST" and request.url.path.endswith("/attempts"):
            self.redelivered.append(int(request.url.path.split("/")[-2]))
            return httpx.Response(202, json={})
        return httpx.Response(404)

    def client(self):
        return GitHubClient(None, transport=httpx.MockTransport(self.handler))


def test_only_events_whose_every_attempt_failed_are_lost():
    since = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
    lost = find_lost(LOG, since)
    assert [d.guid for d in lost] == ["g-down", "g-lost"]  # oldest first
    by_guid = {d.guid: d for d in lost}
    assert by_guid["g-lost"].latest_attempt_id == 5  # newest attempt
    assert by_guid["g-down"].status_code == 0


def test_dry_run_changes_nothing():
    fake = FakeDeliveryLog(LOG)
    with fake.client() as gh:
        lost, sent = redeliver_lost(gh, hours=24, apply=False, now=NOW)
    assert len(lost) == 2 and sent == 0
    assert fake.redelivered == []


def test_apply_redelivers_each_lost_event_once():
    fake = FakeDeliveryLog(LOG)
    with fake.client() as gh:
        _, sent = redeliver_lost(gh, hours=24, apply=True, now=NOW)
    assert sent == 2
    assert sorted(fake.redelivered) == [4, 5]  # never the event that got through


def test_redeliveries_are_capped_per_run(monkeypatch):
    monkeypatch.setattr(redelivery, "MAX_PER_RUN", 1)
    fake = FakeDeliveryLog(LOG)
    with fake.client() as gh:
        lost, sent = redeliver_lost(gh, hours=24, apply=True, now=NOW)
    assert len(lost) == 2 and sent == 1


def test_window_stops_reading_the_log_at_the_cutoff():
    fake = FakeDeliveryLog(LOG)
    with fake.client() as gh:
        lost, _ = redeliver_lost(gh, hours=1.5, now=NOW)  # since 10:30
    assert [d.guid for d in lost] == ["g-lost"]


@pytest.fixture
def cli_app(monkeypatch):
    fake = FakeDeliveryLog(LOG)

    class App:
        def app_client(self):
            return fake.client()

    monkeypatch.setattr("githubtriage.cli.github_app", lambda: App())
    monkeypatch.setattr(
        "githubtriage.redelivery.datetime",
        type("D", (datetime,), {"now": staticmethod(lambda tz=None: NOW)}),
    )
    return fake


def test_cli_dry_run_lists_and_says_how_to_apply(cli_app, capsys):
    assert main(["redeliver"]) == 0
    out = capsys.readouterr().out
    assert "g-lost" in out and "HTTP 503" in out and "no connection" in out
    assert "--apply" in out and cli_app.redelivered == []


def test_cli_apply_redelivers(cli_app, capsys):
    assert main(["redeliver", "--apply"]) == 0
    assert "redeliver 2 of 2" in capsys.readouterr().out


def test_cli_without_the_app_explains(monkeypatch, capsys):
    from githubtriage.github_app import AppNotConfigured

    def no_app():
        raise AppNotConfigured("GITHUB_APP_ID and GITHUB_APP_PRIVATE_KEY_PATH")

    monkeypatch.setattr("githubtriage.cli.github_app", no_app)
    assert main(["redeliver"]) == 1
    assert "delivery log" in capsys.readouterr().err
