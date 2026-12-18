"""R6: ask a maintainer to approve, edit or reject the draft — and wait.

notify -> approval (interrupt) -> route_after_approval

On resume, LangGraph re-runs the paused node FROM THE START, so nothing before
`interrupt()` in `approval` may have side effects. That's why notifying is its own
node: a completed node never re-runs, so the notification goes out exactly once.
"""

import logging
from typing import Literal

from langgraph.types import interrupt

from githubtriage.display import clean_line
from githubtriage.models import (
    ApprovalRequest,
    Decision,
    DuplicateCheck,
    DuplicateMatch,
    DuplicatesReview,
    FieldReview,
    TriageState,
)

logger = logging.getLogger(__name__)

TITLE_CHARS = 120
REASON_CHARS = 300
# Shown under every R2 suggestion, so it isn't acted on unchecked (DESIGN R2:
# duplicates-v1 failed its criteria on dev; update this line with the measure).
UNVERIFIED_NOTE = "unverified model suggestion: dev precision 53%, check before acting"


def build_duplicates_review(check: DuplicateCheck | None) -> DuplicatesReview | None:
    """Only the candidates the model picked; all untrusted text cleaned."""
    if check is None:
        return None
    by_number = {c.number: c for c in check.candidates}
    picks = [("same_problem", check.verdict.duplicate_of)]
    picks += [("related", n) for n in check.verdict.related]
    matches = []
    for kind, number in picks:
        c = by_number.get(number) if number is not None else None
        if c is None:
            continue  # enforce_choice already guarantees this; belt and braces
        matches.append(
            DuplicateMatch(
                kind=kind,
                number=c.number,
                title=clean_line(c.title, TITLE_CHARS),
                url=c.html_url,
                state=c.state + (f", {c.state_reason}" if c.state_reason else ""),
            )
        )
    return DuplicatesReview(
        checked=len(check.candidates),
        matches=matches,
        reasoning=clean_line(check.verdict.reasoning, REASON_CHARS),
    )


def build_approval_request(state: TriageState) -> ApprovalRequest:
    """The minimal view of the state a maintainer needs to decide. Pure function."""
    c = state.classification
    completeness = (
        {
            field: FieldReview(status=check.status, note=check.note)
            for field, check in state.completeness
        }
        if state.completeness is not None
        else None
    )
    return ApprovalRequest(
        repo=state.repo,
        issue_number=state.issue_number,
        issue_title=clean_line(state.issue.title),
        issue_url=f"https://github.com/{state.repo}/issues/{state.issue_number}",
        issue_type=c.type if c else "unclear",
        confidence=c.confidence if c else 0.0,
        reasoning=clean_line(c.reasoning) if c else "",  # model output: untrusted
        completeness=completeness,
        duplicates=build_duplicates_review(state.duplicates),
        draft=state.draft or "",
        errors=list(state.errors),
    )


def notify(state: TriageState) -> dict:
    """Tell maintainers a draft is waiting. Slice 3: a log line (Slack/email later)."""
    logger.info("Draft ready for approval: %s#%s", state.repo, state.issue_number)
    return {}


def approval(state: TriageState) -> dict:
    """Pause until a maintainer decides; resume with their Decision.

    Everything before interrupt() runs again on resume, so it must be pure.
    """
    request = build_approval_request(state)
    # Plain JSON crosses the boundary: no class names to recreate from storage,
    # and the same payload works for the CLI now and an HTTP API later.
    answer = interrupt(request.model_dump(mode="json"))
    # Validate what came back in: the resume value is input from outside the graph.
    return {"decision": Decision.model_validate(answer)}


def route_after_approval(state: TriageState) -> Literal["stale_check", "__end__"]:
    """approve / edit -> stale_check (then post); reject -> end."""
    if state.decision is not None and state.decision.action in ("approve", "edit"):
        return "stale_check"
    return "__end__"  # reject, and the default if no decision is present
