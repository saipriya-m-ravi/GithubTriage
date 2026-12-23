"""R6: ask a maintainer to approve, edit or reject the draft — and wait.

notify -> approval (interrupt) -> route_after_approval

On resume, LangGraph re-runs the paused node FROM THE START, so nothing before
`interrupt()` in `approval` may have side effects. That's why notifying is its own
node: a completed node never re-runs, so the notification goes out exactly once.
"""

import logging
from typing import Literal

from langgraph.types import interrupt

from githubtriage.display import clean_block, clean_line
from githubtriage.models import (
    ApprovalRequest,
    Decision,
    DocsAnswerCheck,
    DocsAnswerReview,
    DuplicateCheck,
    DuplicateMatch,
    DuplicatesReview,
    FieldReview,
    ReproResult,
    ReproReview,
    ReviewPoint,
    SourceLink,
    TriageState,
)

logger = logging.getLogger(__name__)

TITLE_CHARS = 120
REASON_CHARS = 300
POINT_CHARS = 400
# Shown under every R2 suggestion, so it isn't acted on unchecked (DESIGN R2:
# duplicates-v1 failed its criteria on dev; update this line with the measure).
UNVERIFIED_NOTE = "unverified model suggestion: dev precision 53%, check before acting"
# Shown under every R5 answer (DESIGN R5). Quotes are verified in code; whether
# a quote SUPPORTS its point is not — module 6 measures that.
ANSWER_NOTE = (
    "model suggestion from the docs: quotes are checked word for word, "
    "but read the source before relying on a point"
)
# Module 6's pre-registered rule (DESIGN R5): answer points are shown only if
# the prompt passed the support bar (>= 80% of points supported by their
# source). answer-v1 FAILED on dev: 40% (10 of 25 points; judge agreed with
# hand labels 18/20). So the maintainer sees the sections only. The points stay
# in state for evaluation; flip this only for a prompt version that passes.
SHOW_ANSWER_POINTS = False
POINTS_HIDDEN_NOTE = (
    "answer text hidden: answer-v1 failed its quality bar "
    "(40% of points fully supported by their source on dev)"
)


CODE_CHARS = 4_000
OUTPUT_CHARS = 4_000


def build_repro_review(result: ReproResult | None) -> ReproReview | None:
    """R4 for the maintainer. The evidence run's code and output are untrusted
    (from the issue, changed by the model, printed by the snippet): cleaned
    with newlines kept, capped, and escaped again on the page."""
    if result is None:
        return None
    attempt, run = result.attempt, result.evidence
    claimed = None
    if attempt and attempt.verdict:
        claimed = clean_line(
            f"{attempt.verdict.status}: {attempt.verdict.explanation}", REASON_CHARS
        )
    return ReproReview(
        status=result.status,
        reason=clean_line(result.reason, REASON_CHARS),
        claimed=claimed,
        runs=len(attempt.runs) if attempt else 0,
        turns=attempt.turns if attempt else 0,
        tokens=attempt.tokens if attempt else 0,
        evidence_code=clean_block(run.code, CODE_CHARS) if run else None,
        evidence_output=(
            clean_block(f"{run.stdout}\n{run.stderr}".strip(), OUTPUT_CHARS)
            if run
            else None
        ),
        evidence_exit_code=run.exit_code if run else None,
    )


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


def build_docs_answer_review(
    check: DocsAnswerCheck | None, *, show_points: bool | None = None
) -> DocsAnswerReview | None:
    """R5's suggestion as shown to the maintainer. Model text is cleaned for
    display; links come only from the stored sources (never from the model).
    Points appear only while SHOW_ANSWER_POINTS allows (module 6's rule)."""
    if check is None:
        return None
    if show_points is None:
        show_points = SHOW_ANSWER_POINTS
    points = []
    if show_points and check.answer is not None and check.status == "answered":
        points = [
            ReviewPoint(
                text=clean_line(p.text, POINT_CHARS),
                source=p.source,
                quote=clean_line(p.quote, POINT_CHARS),
            )
            for p in check.answer.points
        ]
    sources = [
        SourceLink(
            number=s.number,
            section=clean_line(" > ".join(s.headings), TITLE_CHARS),
            url=s.url,
        )
        for s in check.sources
    ]
    return DocsAnswerReview(
        status=check.status, points=points, sources=sources, attempts=check.attempts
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
        docs_answer=build_docs_answer_review(state.docs_answer),
        draft=state.draft or "",
        errors=list(state.errors),
        provenance=state.provenance,
        repro=build_repro_review(state.repro),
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
    """approve / edit -> stale_check (then post); reject / cancel -> end."""
    if state.decision is not None and state.decision.action in ("approve", "edit"):
        return "stale_check"
    return "__end__"  # reject, cancel, and the default if no decision is present
