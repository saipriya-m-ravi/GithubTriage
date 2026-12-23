"""Redeliver webhooks that never got through (slice 7 module 11).

    githubtriage redeliver               # dry run: show what would be resent
    githubtriage redeliver --apply       # resend them

GitHub records a failed delivery (our server down, the queue down → 503) but
never retries it. Without this, such an issue is never triaged. The App's
delivery log lists every attempt; an event is LOST when none of its attempts
got a 2xx answer. Each lost event is redelivered once, newest attempt first.

Safe to run often (e.g. every 15 minutes once deployed): our queue dedupes on
the delivery id and the event (module 4), so resending something that did get
through after all creates nothing. Capped per run, so a long outage can't turn
into a flood of LLM work at once.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from githubtriage.github_client import GitHubClient

MAX_PER_RUN = 50


@dataclass(frozen=True)
class LostDelivery:
    guid: str  # the X-GitHub-Delivery id, shared by all attempts of one event
    latest_attempt_id: int
    event: str
    action: str | None
    delivered_at: str
    status_code: int  # of the latest attempt; 0 = GitHub couldn't connect


def is_success(attempt: dict) -> bool:
    return 200 <= (attempt.get("status_code") or 0) < 300


def find_lost(attempts: list[dict], since: datetime) -> list[LostDelivery]:
    """Events since `since` whose every attempt failed (attempts newest first)."""
    by_guid: dict[str, list[dict]] = {}
    for attempt in attempts:
        when = datetime.fromisoformat(attempt["delivered_at"])
        if when < since:
            continue
        by_guid.setdefault(attempt["guid"], []).append(attempt)
    lost = []
    for guid, tries in by_guid.items():
        if any(is_success(t) for t in tries):
            continue  # got through at some point: nothing to do
        latest = max(tries, key=lambda t: t["delivered_at"])
        lost.append(
            LostDelivery(
                guid=guid,
                latest_attempt_id=latest["id"],
                event=latest.get("event", ""),
                action=latest.get("action"),
                delivered_at=latest["delivered_at"],
                status_code=latest.get("status_code") or 0,
            )
        )
    return sorted(lost, key=lambda d: d.delivered_at)  # oldest first


def recent_attempts(gh: GitHubClient, since: datetime) -> list[dict]:
    """The delivery log back to `since` (it's newest first: stop there)."""
    attempts = []
    for attempt in gh.list_hook_deliveries():
        when = datetime.fromisoformat(attempt["delivered_at"])
        if when < since:
            break
        attempts.append(attempt)
    return attempts


def redeliver_lost(
    gh: GitHubClient, *, hours: float = 24, apply: bool = False, now=None
) -> tuple[list[LostDelivery], int]:
    """Find lost events in the last `hours`; redeliver them if `apply`.
    Returns (lost events, how many were asked to be redelivered)."""
    since = (now or datetime.now(UTC)) - timedelta(hours=hours)
    lost = find_lost(recent_attempts(gh, since), since)
    sent = 0
    if apply:
        for delivery in lost[:MAX_PER_RUN]:
            gh.redeliver(delivery.latest_attempt_id)
            sent += 1
    return lost, sent
