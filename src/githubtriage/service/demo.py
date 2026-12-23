"""The public demo page (slice 7 module 8): anyone can run the pipeline.

    GET  /demo        a form (title + body), or a sample to start from
    POST /demo/run    run the REAL graph on it, show every step's result

Read-only by construction, not by promise: the run uses a throwaway in-memory
checkpointer and stops where the graph pauses for approval. Nothing ever
resumes it, so it can't reach stale_check or post — and the saver is dropped
when the request ends (nothing stored). R2 and R5 are skipped (run_flags):
there is no indexed project behind a pasted issue.

Every run costs LLM calls (Groq: 8k tokens/minute, a daily cap), so a public
page needs limits. Cheapest checks first, the shared budget last:

    switched on? → input size → per-visitor rate → concurrent runs → daily budget

- per visitor: 5 runs an hour per IP address (in memory, this instance).
  Behind a proxy the IP is the proxy's unless uvicorn trusts its forwarded
  headers (--proxy-headers --forwarded-allow-ips); set that when deploying.
- concurrent: 2 at a time; more → "busy" (protects the real webhook work).
- daily: one counter per UTC day in Postgres, shared by all instances and
  surviving restarts. Taken only after the cheap checks pass, so refused
  requests don't eat the budget. No database → the demo is off (fail closed).
"""

import json
import logging
import threading
import time
from collections import defaultdict, deque
from datetime import UTC, datetime
from pathlib import Path

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse

from githubtriage import db, kill_switch
from githubtriage.checkpointing import memory_checkpointer, new_thread_id, thread_config
from githubtriage.config import settings
from githubtriage.graph import build_graph
from githubtriage.models import Issue, TriageState
from githubtriage.nodes.approval import build_approval_request
from githubtriage.run_flags import DEMO
from githubtriage.runs import run_config_for
from githubtriage.service.approval import page

logger = logging.getLogger(__name__)

DEMO_REPO = "demo/sample"
DEMO_ISSUE = 1
MAX_TITLE_CHARS = 256
MAX_BODY_CHARS = 8_000
VISITOR_WINDOW_SECONDS = 3600
SAMPLES = json.loads(
    (Path(__file__).parent / "demo_samples.json").read_text(encoding="utf-8")
)
STEP_NAMES = {
    "classify": "Classify (R1)",
    "duplicates": "Duplicate search (R2, off in the demo)",
    "join": "Join the parallel branches",
    "completeness": "Completeness check (R3, bugs only)",
    "answer": "Docs answer (R5, off in the demo)",
    "draft": "Draft the reply from templates",
    "notify": "Notify maintainers",
    "approval": "Pause for a maintainer's approval (the demo stops here)",
}


class VisitorLimiter:
    """At most `limit` runs per key in a sliding window (thread-safe)."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._runs: dict[str, deque] = defaultdict(deque)

    def allow(self, key: str, limit: int, window: float) -> bool:
        now = self._clock()
        with self._lock:
            runs = self._runs[key]
            while runs and now - runs[0] >= window:
                runs.popleft()
            if len(runs) >= limit:
                return False
            runs.append(now)
            return True


def take_daily_slot(cap: int) -> bool:
    """One demo run from today's budget, or False if it's used up.

    A single statement, so two visitors can't both take the last slot: the
    row is created at the first run of the day, then incremented only while
    below the cap (the WHERE on the conflict update). No row back = full.
    """
    with db.connect() as conn:
        row = conn.execute(
            """
            INSERT INTO demo_usage (day, runs) VALUES ((now() AT TIME ZONE 'UTC')::date, 1)
            ON CONFLICT (day) DO UPDATE SET runs = demo_usage.runs + 1
            WHERE demo_usage.runs < %s
            RETURNING runs
            """,
            (cap,),
        ).fetchone()
        conn.commit()
    return row is not None


def run_demo(title: str, body: str) -> tuple[list[str], TriageState]:
    """The real graph on the visitor's text, until it pauses. Returns the
    steps in the order they ran, and the state at the pause."""
    state = TriageState(
        repo=DEMO_REPO,
        issue_number=DEMO_ISSUE,
        issue=Issue(
            title=title, body=body, author="demo-visitor", updated_at=datetime.now(UTC)
        ),
    )
    saver = memory_checkpointer()  # dropped when this function returns
    graph = build_graph(checkpointer=saver)
    thread = new_thread_id(DEMO_REPO, DEMO_ISSUE)
    config = run_config_for(DEMO_REPO, DEMO_ISSUE, thread, source="demo")
    config["configurable"][DEMO] = True
    steps = []
    for update in graph.stream(state, config=config, stream_mode="updates"):
        steps.extend(name for name in update if not name.startswith("__"))
    if graph.get_state(thread_config(thread)).next == ("approval",):
        steps.append("approval")
    final = TriageState.model_validate(graph.get_state(thread_config(thread)).values)
    return steps, final


router = APIRouter()


def refused(request: Request, text: str, status: int, retry_after: int | None = None):
    response = page(request, "message.html", status, title="Demo", text=text)
    if retry_after:
        response.headers["Retry-After"] = str(retry_after)
    return response


@router.get("/demo", response_class=HTMLResponse)
def demo_form(request: Request, sample: str = ""):
    if not settings.demo_enabled:
        return refused(request, "The demo is switched off.", 404)
    chosen = next((s for s in SAMPLES if s["key"] == sample), None)
    return page(
        request,
        "demo.html",
        samples=SAMPLES,
        title=chosen["title"] if chosen else "",
        body=chosen["body"] if chosen else "",
        max_title=MAX_TITLE_CHARS,
        max_body=MAX_BODY_CHARS,
    )


@router.post("/demo/run", response_class=HTMLResponse)
def demo_run(request: Request, title: str = Form(""), body: str = Form("")):
    state = request.app.state
    if not settings.demo_enabled:
        return refused(request, "The demo is switched off.", 404)
    try:
        if kill_switch.is_paused():
            return refused(request, "The demo is paused right now.", 503)
    except db.DatabaseUnavailable:
        return refused(request, "The demo is unavailable right now.", 503)
    title, body = title.strip(), body.strip()
    if not title or len(title) > MAX_TITLE_CHARS or len(body) > MAX_BODY_CHARS:
        return refused(
            request,
            f"Give a title (up to {MAX_TITLE_CHARS} characters) and a body "
            f"(up to {MAX_BODY_CHARS}).",
            400,
        )
    visitor = request.client.host if request.client else "unknown"
    if not state.demo_visitors.allow(
        visitor, settings.demo_runs_per_visitor, VISITOR_WINDOW_SECONDS
    ):
        return refused(
            request, "You've reached the demo's hourly limit. Try later.", 429, 3600
        )
    if not state.demo_slots.acquire(blocking=False):
        return refused(request, "The demo is busy. Try again in a minute.", 429, 60)
    try:
        try:
            has_budget = state.demo_budget(settings.demo_daily_runs)
        except (db.DatabaseNotConfigured, db.DatabaseUnavailable):
            return refused(request, "The demo is unavailable right now.", 503)
        if not has_budget:
            return refused(
                request, "The demo's daily budget is used up. Back tomorrow.", 429
            )
        steps, final = run_demo(title, body)
    finally:
        state.demo_slots.release()
    # Never the visitor's text in our logs: only that a run happened.
    logger.info(
        "demo run: %s, %d steps",
        final.classification and final.classification.type,
        len(steps),
    )
    return page(
        request,
        "demo_result.html",
        steps=[STEP_NAMES.get(s, s) for s in steps],
        req=build_approval_request(final),
        title=title,
    )
