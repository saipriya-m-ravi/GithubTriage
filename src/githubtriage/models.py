import operator
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, Field, field_validator, model_validator


class Issue(BaseModel):
    title: str
    body: str
    author: str
    # Timezone-aware (GitHub sends UTC, e.g. "2026-11-05T10:00:00Z"): naive vs
    # aware comparisons raise.
    updated_at: AwareDatetime
    # R2's time-travel rule: only issues created before this one are candidates.
    # None for local issue files (then: everything indexed so far).
    created_at: AwareDatetime | None = None
    # Set when the issue was fetched from GitHub; None for local issue files.
    # The stale check only runs for issues that exist on GitHub.
    html_url: str | None = None

    @field_validator("body", mode="before")
    @classmethod
    def none_to_empty(cls, value):
        return "" if value is None else value


class Classification(BaseModel):
    """Classification of a GitHub issue by what the reporter is asking for."""

    type: Literal["question", "bug", "feature", "docs", "unclear"] = Field(
        description=(
            "What the reporter is doing. "
            "bug: reports that existing behaviour is broken, crashes, or gives wrong results. "
            "feature: asks for new behaviour, or an improvement to something that works as designed. "
            "question: asks how to do something or how something works; nothing is reported as broken. "
            "docs: reports that documentation is wrong, outdated, unclear, or missing "
            "(the fix is a change to the docs, not an answer). "
            "unclear: the issue mixes several types, or has too little information to decide."
        )
    )
    confidence: float = Field(
        ge=0,
        le=1,
        description=(
            "How certain you are of the chosen type, from 0 to 1. "
            "Use below 0.5 when torn between two types."
        ),
    )
    reasoning: str = Field(
        description=(
            "One sentence (max 25 words) naming or quoting the words in the issue "
            "that led to this type."
        )
    )


FieldStatus = Literal["missing", "vague", "ok", "not_needed"]


class FieldCheck(BaseModel):
    """Assessment of one piece of information a maintainer needs."""

    status: FieldStatus = Field(
        description=(
            "missing: the issue does not give this information at all. "
            "vague: it is mentioned but not usable (see the field's own description). "
            "ok: it is given clearly enough for a maintainer to act on. "
            "not_needed: this information does not apply to this issue."
        )
    )
    note: str = Field(
        description=(
            "If missing or vague: a short, polite phrase (max 15 words) saying exactly "
            "what to add, written so it can be shown to the reporter, e.g. "
            "\"the exact version number, not 'latest'\". "
            "If ok or not_needed: an empty string."
        )
    )


class Completeness(BaseModel):
    """Whether a bug report contains what a maintainer needs to reproduce it."""

    version: FieldCheck = Field(
        description=(
            "The version of the project the reporter is using. "
            "ok: a specific version such as 2.3.0. "
            "vague: 'latest', 'master', 'the new one', or only a date. "
            "Never not_needed for a bug."
        )
    )
    repro_steps: FieldCheck = Field(
        description=(
            "Steps or a code snippet someone else could follow to see the problem. "
            "ok: concrete steps or runnable code. "
            "vague: only a description of the symptom, e.g. 'it crashes when I use it'. "
            "Never not_needed for a bug."
        )
    )
    logs: FieldCheck = Field(
        description=(
            "Error messages, tracebacks or log output. "
            "ok: the error text or traceback is included. "
            "missing: an error, exception or crash is described but its text is not given. "
            "not_needed: no error, exception or crash is described "
            "(e.g. the code runs but returns a wrong value)."
        )
    )


class DuplicateVerdict(BaseModel):
    """Whether a new issue reports the same problem as one of the candidates."""

    duplicate_of: int | None = Field(
        description=(
            "The number of the ONE candidate that reports the same underlying "
            "problem — fixing that issue would fix this one. null if none does, "
            "or if you are not sure: a wrong 'duplicate' dismisses a real issue, "
            "a missed one only costs a maintainer a quick search. Sharing a "
            "topic, a class or an error type is NOT enough."
        )
    )
    related: list[int] = Field(
        description=(
            "Numbers of other candidates about a closely related problem worth "
            "a maintainer's look, but not the same one. Empty if none."
        )
    )
    reasoning: str = Field(
        description=(
            "One or two sentences (max 40 words): what the shared root cause is, "
            "or why no candidate is the same problem."
        )
    )


class CandidateRef(BaseModel):
    """An earlier issue Stage 1 showed to Stage 2 — enough to link to it."""

    number: int
    title: str
    html_url: str
    state: str
    state_reason: str | None = None


class DuplicateCheck(BaseModel):
    """R2's result: the verdict plus exactly what the model was shown (evidence,
    and the titles/links the maintainer note needs). Internal only — never a
    public "duplicate" claim (DESIGN R2, decision 2026-12-17)."""

    verdict: DuplicateVerdict
    candidates: list[CandidateRef]


class AnswerPoint(BaseModel):
    """One claim of a docs answer, tied to the evidence for it (R5)."""

    text: str = Field(
        description=(
            "One point answering the question, in your own words (max 60 words). "
            "Write code, decorator and function names in backticks. No links, "
            "no @mentions, no images, no HTML."
        )
    )
    source: int = Field(
        description="The number of the ONE source that supports this point, e.g. 2."
    )
    quote: str = Field(
        description=(
            "A passage copied WORD FOR WORD from that source (one phrase or "
            "sentence, 20-300 characters) that supports the point. It is checked "
            "automatically: a quote not found in the source rejects the answer."
        )
    )


class DocsAnswer(BaseModel):
    """The model's answer to a question, from the docs sources only (R5).

    No URL field on purpose (choose, don't write): links are built in code from
    the sources' stored URLs.
    """

    covered: bool = Field(
        description=(
            "true only if the sources answer the question. false if they don't — "
            "that is a correct, useful answer; never guess."
        )
    )
    points: list[AnswerPoint] = Field(
        description="1 to 3 points if covered; empty if not covered."
    )


class DocSource(BaseModel):
    """A docs section exactly as the answer model was shown it (evidence)."""

    number: int  # [1]..[n] in the prompt
    source_id: str
    headings: list[str]
    url: str
    text: str  # as SHOWN (sanitised, cut): quotes are checked against this
    distance: float


class DocsAnswerCheck(BaseModel):
    """R5's result for the maintainer: the checked answer plus its evidence.
    Internal only — never posted (DESIGN R5, module 3 outcome)."""

    status: Literal["answered", "not_covered", "failed_checks", "no_sources"]
    answer: DocsAnswer | None  # only when it passed the checks
    sources: list[DocSource]
    attempts: int  # LLM calls made: 0, 1 or 2
    problems: list[str] = []  # the last failed attempt's check results
    prompt_version: str


class Decision(BaseModel):
    """A maintainer's decision on a draft (R6). Also an audit record and a label."""

    # "cancel" is never a person's choice: the system ends a waiting draft that a
    # newer triage of the same issue replaced (slice 7 module 6). Kept apart from
    # "reject" so the audit trail says who really decided.
    action: Literal["approve", "edit", "reject", "cancel"]
    edited_body: str | None = None  # the replacement reply; only for "edit"
    reason: str | None = None  # optional, mostly for "reject"
    approver: str  # who decided (GitHub username once auth exists, slice 7)
    decided_at: AwareDatetime  # timezone-aware, so it compares safely with GitHub times

    @model_validator(mode="after")
    def edited_body_only_for_edit(self) -> "Decision":
        has_body = bool(self.edited_body and self.edited_body.strip())
        if self.action == "edit" and not has_body:
            raise ValueError("an 'edit' decision needs a non-empty edited_body")
        if self.action != "edit" and self.edited_body is not None:
            raise ValueError("edited_body is only allowed for an 'edit' decision")
        return self


class FieldReview(BaseModel):
    """One completeness field as shown to a maintainer (status + the LLM's note)."""

    status: FieldStatus
    note: str


class DuplicateMatch(BaseModel):
    """One earlier issue the model picked, as shown to a maintainer."""

    kind: Literal["same_problem", "related"]
    number: int
    title: str  # cleaned for display
    url: str
    state: str  # "open", "closed, completed", "closed, not_planned"


class DuplicatesReview(BaseModel):
    """R2's suggestion for the maintainer — internal, never in the public reply."""

    checked: int  # how many earlier issues the model compared
    matches: list[DuplicateMatch]  # what it picked; empty = none found
    reasoning: str  # the model's reason, cleaned and capped


class SourceLink(BaseModel):
    """A docs section shown to the maintainer: number, where it is, link."""

    number: int
    section: str  # "Validators > Field validators", cleaned for display
    url: str  # from the index (our data, live-verified in module 1)


class ReviewPoint(BaseModel):
    """One checked answer point as shown to a maintainer."""

    text: str  # cleaned model output
    source: int
    quote: str  # cleaned; verified word for word in the source


class DocsAnswerReview(BaseModel):
    """R5's suggestion for the maintainer — internal, never in the public reply."""

    status: Literal["answered", "not_covered", "failed_checks", "no_sources"]
    points: list[ReviewPoint]  # empty unless answered
    sources: list[SourceLink]  # what the model was shown, in order
    attempts: int


class SandboxRun(BaseModel):
    """One run of a snippet in the sandbox, recorded by OUR code (slice 8).
    A reproduction verdict must point at one of these (evidence_run_id) — the
    model's word that something failed isn't enough (DESIGN R4)."""

    run_id: str
    code: str
    pydantic_version: str
    exit_code: int | None  # None = killed by the timeout
    stdout: str  # capped + redacted
    stderr: str
    duration_seconds: float
    timed_out: bool
    truncated: bool


class SubmittedVerdict(BaseModel):
    """What the reproduction agent may say when it stops (submit_verdict's
    arguments). No script field: the maintainer is shown the code of the run
    it cites, as recorded by us — the model chooses a run, it doesn't write
    the evidence. ("not_attempted" isn't here: that's the gate's call, module 4.)"""

    status: Literal["reproduced", "not_reproduced", "inconclusive"]
    evidence_run_id: str | None = Field(
        default=None,
        description="run_id of the run that shows it (required for reproduced "
        "and not_reproduced)",
    )
    explanation: str = Field(
        max_length=600, description="1-3 sentences for the maintainer"
    )


class ReproAttempt(BaseModel):
    """One reproduction attempt as it happened (slice 8 module 3). Module 5
    checks the verdict against the recorded runs before anyone sees it."""

    verdict: SubmittedVerdict | None  # None: stopped without a verdict
    runs: list[SandboxRun]
    turns: int  # model calls made
    tokens: int
    stop_reason: Literal["verdict", "turn_limit", "token_budget", "no_tool_call"]
    prompt_version: str


class ReproResult(BaseModel):
    """R4's result, as stored in the state (slice 8 module 4).

    not_attempted: the gate said no (reason says why) — no LLM, no sandbox.
    Otherwise the agent ran, and its verdict passed through the evidence check
    (repro_evidence.check_verdict): a claim that fails a check is stored as
    inconclusive with the reason — nothing says "reproduced" unchecked."""

    status: Literal["not_attempted", "reproduced", "not_reproduced", "inconclusive"]
    reason: str  # the gate's reason, or what the check found
    attempt: ReproAttempt | None = None
    # The run that backs the status, as recorded by our code: the maintainer
    # sees its code and output, not the model's account of it.
    evidence: SandboxRun | None = None


class Provenance(BaseModel):
    """What produced a draft (slice 7 module 11, DESIGN §5.3): saved with the
    run, so "why did it say that?" can be answered from the run alone —
    months later, after prompts and models have changed. (Traces carry this
    too, but tracing is off by default and traces expire.)"""

    model: str
    reasoning_effort: str | None = None
    prompts: dict[str, str]  # step → prompt version, e.g. classify → classify-v1
    app_version: str
    source: str  # who started the run: cli / worker / web / demo
    # What started it, e.g. "webhook delivery <id>" — links the run to the
    # delivery and its job (and their log lines) in the data, not only in logs.
    trigger: str | None = None


class ReproReview(BaseModel):
    """R4 as shown to a maintainer (slice 8 module 6): the checked status, why,
    the agent's own claim, and the evidence run's code and output — all
    cleaned for display. Never part of the public reply."""

    status: str
    reason: str
    claimed: str | None = None  # the agent's verdict + explanation, as it said
    runs: int = 0
    turns: int = 0
    tokens: int = 0
    evidence_code: str | None = None
    evidence_output: str | None = None
    evidence_exit_code: int | None = None


class ApprovalRequest(BaseModel):
    """What a maintainer sees when asked to approve a draft — the interrupt payload.

    An explicit, minimal view of the state for the graph → UI boundary (CLI now,
    approval page in slice 7): stable while internal state changes, and only what's
    needed. The issue body is deliberately left out — maintainers read it on GitHub
    via issue_url, so we don't re-render untrusted text (XSS sink, DESIGN §5.5).
    """

    repo: str
    issue_number: int
    issue_title: str
    issue_url: str
    issue_type: str
    confidence: float
    reasoning: str
    # None = completeness wasn't checked (not a bug, or the check failed).
    completeness: dict[str, FieldReview] | None
    # None = R2 didn't run (disabled or failed — `errors` says which).
    duplicates: DuplicatesReview | None = None
    # None = R5 didn't run (not a question, disabled, or failed).
    docs_answer: DocsAnswerReview | None = None
    draft: str
    errors: list[str]
    # What produced this draft (model, prompt versions); None for runs saved
    # before slice 7 module 11.
    provenance: Provenance | None = None
    # None = R4 didn't run (not a bug, switched off, or failed).
    repro: ReproReview | None = None


class TriageState(BaseModel):
    repo: str
    issue_number: int
    issue: Issue
    provenance: Provenance | None = None
    # R4 (slice 8): None = the step didn't run (not a bug, switched off, demo).
    repro: ReproResult | None = None
    classification: Classification | None = None
    completeness: Completeness | None = None  # None until R3 runs, or if skipped
    # R2 — runs in parallel with classify; None if disabled, failed or not run.
    # Written ONLY by the duplicates node: parallel branches must not write the
    # same field (no reducer → InvalidUpdateError).
    duplicates: DuplicateCheck | None = None
    # R5 — only for questions; None if not a question, disabled or failed.
    docs_answer: DocsAnswerCheck | None = None
    draft: str | None = None
    # R6 — None until the maintainer decides / the comment is posted.
    decision: Decision | None = None
    posted_comment_id: str | None = None  # set once posted; prevents posting twice
    # Set if the issue changed after triage (edited, or new comments): the draft is
    # discarded, not posted, and the maintainer is asked to re-triage.
    stale_reason: str | None = None
    errors: Annotated[list[str], operator.add] = []
