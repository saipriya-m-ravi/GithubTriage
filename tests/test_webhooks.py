"""Slice 7 modules 2 + 4: the webhook endpoint — signature first, then parse,
loop guard, enqueue (with dedupe), 202.

Payloads are hand-written in GitHub's shape for now; a recorded real delivery
joins them in module 5 (with the relay).
"""

import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from githubtriage.config import settings
from githubtriage.service import app as service_app
from githubtriage.service import webhooks
from githubtriage.service.webhooks import WebhookJob, signature_is_valid

SECRET = "test-webhook-secret"


def issues_payload(action="opened", **overrides):
    payload = {
        "action": action,
        "issue": {"number": 42, "title": "T", "body": "B", "user": {"login": "u1"}},
        "repository": {"full_name": "owner/repo", "private": False},
        "sender": {"login": "u1", "type": "User"},
        "installation": {"id": 777},
    }
    payload.update(overrides)
    return payload


def sign(body: bytes, secret: str = SECRET) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


class FakeQueue(list):
    """Same contract as jobs.enqueue_job: True = new, False = a repeat (same
    delivery id, or the same event under another id). A list, so tests can
    compare what was queued; `error` makes it behave like a database outage."""

    def __init__(self):
        super().__init__()
        self.error = None

    def __call__(self, job: WebhookJob) -> bool:
        if self.error:
            raise self.error
        for queued in self:
            if queued.delivery_id == job.delivery_id or (
                queued.repo.lower(),
                queued.issue_number,
                queued.action,
            ) == (job.repo.lower(), job.issue_number, job.action):
                return False
        self.append(job)
        return True


@pytest.fixture
def jobs():
    return FakeQueue()


@pytest.fixture
def client(jobs, monkeypatch):
    monkeypatch.setattr(settings, "github_webhook_secret", SecretStr(SECRET))
    with TestClient(service_app.create_app(enqueue=jobs)) as c:
        yield c


def deliver(client, payload, *, event="issues", delivery="d-1", signature=None):
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    headers = {
        "content-type": "application/json",
        "x-github-event": event,
        "x-hub-signature-256": signature if signature is not None else sign(body),
    }
    if delivery:
        headers["x-github-delivery"] = delivery
    return client.post("/webhook", content=body, headers=headers)


# --- accepted ---


def test_opened_issue_is_accepted_and_enqueued(client, jobs):
    r = deliver(client, issues_payload())
    assert r.status_code == 202
    assert r.json() == {"status": "accepted"}
    assert jobs == [
        WebhookJob(
            delivery_id="d-1",
            event="issues",
            action="opened",
            repo="owner/repo",
            issue_number=42,
            installation_id=777,
            sender_login="u1",
            sender_type="User",
        )
    ]


def test_job_carries_identifiers_only_never_the_issue_text(client, jobs):
    deliver(client, issues_payload())
    assert set(WebhookJob.model_fields) >= {"repo", "issue_number"}
    dumped = jobs[0].model_dump_json()
    assert '"T"' not in dumped and '"B"' not in dumped


def test_repo_webhook_without_installation_still_works(client, jobs):
    payload = issues_payload()
    del payload["installation"]
    assert deliver(client, payload).status_code == 202
    assert jobs[0].installation_id is None


def test_ping_proves_url_and_secret(client, jobs):
    r = deliver(
        client, {"zen": "Keep it logically awesome.", "hook_id": 1}, event="ping"
    )
    assert r.status_code == 200 and r.json() == {"status": "pong"}
    assert jobs == []


@pytest.mark.parametrize(
    ("event", "payload", "reason"),
    [
        ("issue_comment", {"action": "created"}, "event"),
        ("issues", issues_payload(action="edited"), "action"),
        ("issues", issues_payload(action="closed"), "action"),
    ],
)
def test_other_events_are_acknowledged_and_ignored(
    client, jobs, event, payload, reason
):
    r = deliver(client, payload, event=event)
    assert r.status_code == 200
    assert r.json() == {"status": "ignored", "reason": reason}
    assert jobs == []


# --- refused: the signature ---


def test_missing_signature_is_refused(client, jobs):
    body = json.dumps(issues_payload()).encode()
    r = client.post(
        "/webhook",
        content=body,
        headers={"x-github-event": "issues", "x-github-delivery": "d"},
    )
    assert r.status_code == 401
    assert jobs == []


def test_signature_with_another_secret_is_refused(client, jobs):
    body = json.dumps(issues_payload()).encode()
    r = deliver(client, body, signature=sign(body, secret="guessed"))
    assert r.status_code == 401
    assert jobs == []


def test_body_changed_after_signing_is_refused(client, jobs):
    original = json.dumps(issues_payload()).encode()
    tampered = original.replace(b'"number": 42', b'"number": 43')
    r = deliver(client, tampered, signature=sign(original))
    assert r.status_code == 401
    assert jobs == []


def test_signature_covers_exact_bytes_not_the_json_meaning(client, jobs):
    # Same JSON, different whitespace: a different message. This is why we
    # verify the raw body and must never re-serialise before checking.
    payload = issues_payload()
    compact = json.dumps(payload, separators=(",", ":")).encode()
    spaced = json.dumps(payload, indent=2).encode()
    assert deliver(client, spaced, signature=sign(compact)).status_code == 401


def test_old_sha1_header_format_is_refused(client, jobs):
    body = json.dumps(issues_payload()).encode()
    sha1 = "sha1=" + hmac.new(SECRET.encode(), body, hashlib.sha1).hexdigest()
    assert deliver(client, body, signature=sha1).status_code == 401


def test_no_secret_configured_refuses_everything(jobs, monkeypatch):
    # Fail closed: without a secret we can't tell GitHub from anyone.
    with TestClient(service_app.create_app(enqueue=jobs)) as c:
        body = json.dumps(issues_payload()).encode()
        r = deliver(c, body, signature=sign(body))
    assert r.status_code == 503
    assert jobs == []


def test_empty_secret_counts_as_not_configured(jobs, monkeypatch):
    monkeypatch.setattr(settings, "github_webhook_secret", SecretStr(""))
    with TestClient(service_app.create_app(enqueue=jobs)) as c:
        body = json.dumps(issues_payload()).encode()
        # An empty-key HMAC is computable by anyone: must not be accepted.
        r = deliver(c, body, signature=sign(body, secret=""))
    assert r.status_code == 503


# --- refused: after the signature ---


def test_body_over_the_limit_is_refused_before_anything_else(client, jobs, monkeypatch):
    monkeypatch.setattr(webhooks, "MAX_BODY_BYTES", 100)
    body = json.dumps(issues_payload()).encode()
    assert len(body) > 100
    assert deliver(client, body).status_code == 413
    assert jobs == []


def test_signed_but_not_json_is_a_bad_request(client, jobs):
    assert deliver(client, b"not json").status_code == 400


def test_signed_but_unexpected_shape_is_a_bad_request(client, jobs):
    payload = issues_payload()
    del payload["repository"]
    assert deliver(client, payload).status_code == 400
    assert jobs == []


def test_signed_but_bad_repo_name_is_a_bad_request(client, jobs):
    payload = issues_payload(repository={"full_name": "../../etc"})
    assert deliver(client, payload).status_code == 400


def test_missing_delivery_id_is_a_bad_request(client, jobs):
    assert deliver(client, issues_payload(), delivery="").status_code == 400


def test_responses_never_echo_the_request(client):
    payload = issues_payload(repository={"full_name": "<script>x</script>"})
    r = deliver(client, payload)
    assert "script" not in r.text


# --- the comparison itself ---


def test_signature_check_unit():
    body = b"{}"
    good = sign(body)
    assert signature_is_valid(SECRET.encode(), body, good)
    assert not signature_is_valid(SECRET.encode(), body, None)
    assert not signature_is_valid(SECRET.encode(), body, good[:-1] + "0")
    assert not signature_is_valid(SECRET.encode(), body, good.removeprefix("sha256="))


# --- module 4: repeats, bots, the queue down ---


def test_same_delivery_twice_is_queued_once(client, jobs):
    assert deliver(client, issues_payload(), delivery="d-1").status_code == 202
    r = deliver(client, issues_payload(), delivery="d-1")
    assert r.status_code == 200  # 2xx, so GitHub stops resending it
    assert r.json() == {"status": "duplicate"}
    assert len(jobs) == 1


def test_same_event_under_another_delivery_id_is_queued_once(client, jobs):
    deliver(client, issues_payload(), delivery="d-1")
    r = deliver(client, issues_payload(), delivery="d-2")
    assert r.json() == {"status": "duplicate"}
    assert len(jobs) == 1


def test_another_issue_is_a_new_job(client, jobs):
    deliver(client, issues_payload(), delivery="d-1")
    other = issues_payload(issue={"number": 43})
    assert deliver(client, other, delivery="d-2").status_code == 202
    assert len(jobs) == 2


def test_our_own_bot_never_triggers_a_triage(client, jobs):
    payload = issues_payload(
        sender={"login": "saipriya-githubtriage[bot]", "type": "Bot"}
    )
    r = deliver(client, payload)
    assert r.status_code == 200
    assert r.json() == {"status": "ignored", "reason": "bot"}
    assert jobs == []


def test_any_bot_is_ignored_whatever_its_name(client, jobs):
    payload = issues_payload(sender={"login": "renovate[bot]", "type": "Bot"})
    assert deliver(client, payload).json()["reason"] == "bot"
    assert jobs == []


def test_a_person_named_like_a_bot_is_not_ignored(client, jobs):
    # The guard trusts GitHub's account type, not the name.
    payload = issues_payload(sender={"login": "botty", "type": "User"})
    assert deliver(client, payload).status_code == 202


@pytest.mark.parametrize("error", ["unavailable", "not_configured"])
def test_queue_down_is_503_so_github_records_a_failure(client, jobs, error):
    from githubtriage import db

    jobs.error = (
        db.DatabaseUnavailable("x")
        if error == "unavailable"
        else db.DatabaseNotConfigured("x")
    )
    r = deliver(client, issues_payload())
    assert r.status_code == 503
    assert r.json() == {"status": "unavailable"}


def test_overlong_delivery_id_is_a_bad_request(client, jobs):
    r = deliver(client, issues_payload(), delivery="x" * 101)
    assert r.status_code == 400
    assert jobs == []


# --- real deliveries (module 5): recorded from GitHub via the relay, anonymised


def recorded(name):
    from pathlib import Path

    path = Path(__file__).parent / "fixtures" / "webhooks" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_real_opened_delivery_becomes_a_job(client, jobs):
    fixture = recorded("issues_opened")
    r = deliver(
        client,
        fixture["body"],
        event=fixture["headers"]["x-github-event"],
        delivery=fixture["headers"]["x-github-delivery"],
    )
    assert r.status_code == 202
    (job,) = jobs
    assert (job.repo, job.issue_number) == ("maintainer1/githubtriage-sandbox", 4)
    assert job.installation_id == fixture["body"]["installation"]["id"]
    assert job.sender_type == "User"


def test_real_status_changed_delivery_is_ignored(client, jobs):
    # Found live: GitHub sends `issues` / `status_changed` alongside `opened`
    # when an issue is created. Only `opened` starts a triage.
    fixture = recorded("issues_status_changed")
    r = deliver(
        client,
        fixture["body"],
        event=fixture["headers"]["x-github-event"],
        delivery=fixture["headers"]["x-github-delivery"],
    )
    assert r.json() == {"status": "ignored", "reason": "action"}
    assert jobs == []
