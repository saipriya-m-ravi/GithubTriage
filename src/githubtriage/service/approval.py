"""The approval page (slice 7 module 7): maintainers review and decide drafts.

Pages are server-rendered with Jinja2, AUTOESCAPE ON: every value is
HTML-escaped when it's put in the page, so text like `<script>` in a title or a
draft shows as text instead of running. Nothing is ever marked `|safe`.
The issue body is never shown (read it on GitHub) — less untrusted text here.

No JavaScript at all: plain HTML forms. That lets the Content-Security-Policy
forbid scripts entirely (app.py), so even an escaping mistake can't run code.

Each handler is a plain `def` (FastAPI runs it in the thread pool) because it
waits on GitHub and the database.
"""

import logging
from pathlib import Path

import jinja2
from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from langgraph.types import Command
from pydantic import ValidationError

from githubtriage.checkpointing import parse_thread_id, thread_config
from githubtriage.config import settings
from githubtriage.github_client import GitHubError
from githubtriage.kill_switch import PausedError
from githubtriage.logging_setup import bind
from githubtriage.models import Decision, TriageState
from githubtriage.nodes.approval import (
    ANSWER_NOTE,
    POINTS_HIDDEN_NOTE,
    UNVERIFIED_NOTE,
    build_approval_request,
)
from githubtriage.runs import run_config_for
from githubtriage.service.auth import can_approve, csrf_ok, csrf_token, current_login

logger = logging.getLogger(__name__)

# GitHub's comment limit is 65,536 characters; leave room for marker + footer.
MAX_EDITED_CHARS = 60_000
DECISIONS = {"approve", "edit", "reject"}  # never "cancel": that's the system's

TEMPLATES = Jinja2Templates(
    env=jinja2.Environment(
        loader=jinja2.FileSystemLoader(Path(__file__).parent / "templates"),
        autoescape=True,  # explicit, not left to a default
    )
)

router = APIRouter()


def page(request: Request, name: str, status: int = 200, **context) -> HTMLResponse:
    login = current_login(request)
    return TEMPLATES.TemplateResponse(
        request,
        name,
        {
            "login": login,
            "csrf": csrf_token(request) if login else "",
            "unverified_note": UNVERIFIED_NOTE,
            "answer_note": ANSWER_NOTE,
            "points_hidden_note": POINTS_HIDDEN_NOTE,
            "demo_enabled": settings.demo_enabled,
            **context,
        },
        status_code=status,
    )


def message(request: Request, title: str, text: str, status: int) -> HTMLResponse:
    return page(request, "message.html", status, title=title, text=text)


def waiting_state(request: Request, thread: str) -> TriageState | None:
    snapshot = request.app.state.graph.get_state(thread_config(thread))
    if snapshot.next != ("approval",):
        return None
    return TriageState.model_validate(snapshot.values)


ERRORS = {
    "login_failed": "Login didn't complete. Please try again.",
    "login_not_configured": "Login isn't set up on this server yet.",
}


@router.get("/", response_class=HTMLResponse)
def index(request: Request, error: str = ""):
    login = current_login(request)
    if login is None:
        return page(request, "index.html", error=ERRORS.get(error))
    drafts, allowed = [], {}
    for thread in request.app.state.recent_runs():
        repo, _ = parse_thread_id(thread)
        # Only drafts of repos this person may approve: drafts hold internal
        # notes (LLM reasoning) that aren't for everyone with a GitHub account.
        if repo not in allowed:
            allowed[repo] = can_approve(repo, login)
        if not allowed[repo]:
            continue
        state = waiting_state(request, thread)
        if state is not None:
            drafts.append({"thread": thread, "req": build_approval_request(state)})
    return page(request, "index.html", drafts=drafts, error=ERRORS.get(error))


@router.get("/run", response_class=HTMLResponse)
def show_run(request: Request, id: str = ""):
    login = current_login(request)
    if login is None:
        return RedirectResponse("/", status_code=303)
    try:
        repo, _ = parse_thread_id(id)
    except ValueError:
        return message(request, "Not found", "That isn't a run id.", 404)
    if not can_approve(repo, login):
        return message(
            request, "Not allowed", f"You can't approve drafts for {repo}.", 403
        )
    state = waiting_state(request, id)
    if state is None:
        return message(
            request,
            "Not waiting",
            "This draft isn't waiting for a decision any more (decided, or "
            "replaced by a newer triage of the same issue).",
            409,
        )
    return page(request, "run.html", thread=id, req=build_approval_request(state))


@router.post("/run/decide", response_class=HTMLResponse)
def decide(
    request: Request,
    id: str = Form(""),
    action: str = Form(""),
    edited_body: str = Form(""),
    reason: str = Form(""),
    csrf: str = Form(""),
):
    login = current_login(request)
    if login is None:
        return RedirectResponse("/", status_code=303)
    if not csrf_ok(request, csrf):
        return message(request, "Refused", "The form expired. Reload and retry.", 403)
    try:
        repo, number = parse_thread_id(id)
    except ValueError:
        return message(request, "Not found", "That isn't a run id.", 404)
    if action not in DECISIONS:
        return message(request, "Refused", "Unknown decision.", 400)
    if len(edited_body) > MAX_EDITED_CHARS:
        return message(request, "Too long", "The edited reply is too long.", 400)
    # Asked again here, not trusted from the page view: roles can change.
    if not can_approve(repo, login):
        return message(
            request, "Not allowed", f"You can't approve drafts for {repo}.", 403
        )
    if waiting_state(request, id) is None:
        return message(
            request, "Not waiting", "This draft isn't waiting any more.", 409
        )
    try:
        decision = Decision.model_validate(
            {
                "action": action,
                "edited_body": edited_body if action == "edit" else None,
                "reason": reason.strip() or None,
                "approver": login,  # the GitHub login, from the session
                "decided_at": request.app.state.now(),
            }
        )
    except ValidationError:
        return message(request, "Refused", "An edit needs a non-empty reply text.", 400)

    graph = request.app.state.graph
    try:
        # Lines logged while posting (stale check, lock, GitHub) carry the run
        # and who decided — the same run id the worker logged when drafting.
        with bind(run=id, approver=login):
            graph.invoke(
                Command(resume=decision.model_dump(mode="json")),
                config=run_config_for(repo, number, id, source="web"),
            )
    except (GitHubError, ValueError, PausedError) as e:
        # The run stays at the failed step (stale_check / post) with the
        # decision saved: it can be retried without deciding again.
        logger.warning("decision on %s: posting failed (%s)", id, type(e).__name__)
        return page(
            request,
            "result.html",
            502,
            thread=id,
            outcome="error",
            error=type(e).__name__,
        )

    result = TriageState.model_validate(graph.get_state(thread_config(id)).values)
    if action == "reject":
        outcome = "rejected"
    elif result.posted_comment_id:
        outcome = "posted"
    elif result.stale_reason:
        outcome = "stale"
    else:
        outcome = "unknown"
    logger.info("decision on %s by %s: %s -> %s", id, login, action, outcome)
    return page(request, "result.html", thread=id, outcome=outcome, result=result)
