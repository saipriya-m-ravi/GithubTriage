"""Slice 8 module 6: R4 in the draft (fixed wording only) and in the
maintainer views (everything, cleaned)."""

from datetime import UTC, datetime

import pytest

from githubtriage import cli
from githubtriage.display import clean_block
from githubtriage.models import (
    Issue,
    ReproAttempt,
    ReproResult,
    SandboxRun,
    SubmittedVerdict,
    TriageState,
)
from githubtriage.nodes.approval import build_approval_request, build_repro_review
from githubtriage.nodes.draft import REPRO_MESSAGES, draft

ESC = "\x1b"
HOSTILE_OUTPUT = (
    "ValidationError [type=model_type]\n"
    "Visit https://evil.example and @everyone see ![x](https://evil.example/t.png)"
    f"{ESC}[2J"
)


def run(version="2.14.4", stdout=HOSTILE_OUTPUT):
    return SandboxRun(
        run_id="r1",
        code="from pydantic import BaseModel\nUser(address=None)",
        pydantic_version=version,
        exit_code=1,
        stdout=stdout,
        stderr="",
        duration_seconds=1.0,
        timed_out=False,
        truncated=False,
    )


def result(status="reproduced", evidence=True, version="2.14.4"):
    attempt = ReproAttempt(
        verdict=SubmittedVerdict(
            status="reproduced", evidence_run_id="r1", explanation="It fails."
        ),
        runs=[run(version)],
        turns=2,
        tokens=900,
        stop_reason="verdict",
        prompt_version="repro-v2",
    )
    return ReproResult(
        status=status,
        reason="the run shows model_type, as reported",
        attempt=attempt,
        evidence=run(version) if evidence else None,
    )


def state(repro=None):
    return TriageState(
        repo="pydantic/pydantic",
        issue_number=1,
        issue=Issue(title="t", body="b", author="ana", updated_at=datetime.now(UTC)),
        repro=repro,
    )


# --- the public draft: fixed sentences, verified results only ---


def test_public_sentence_is_off_by_the_7b_decision():
    # Dev 2026-12-24: coverage 71% < the baseline's 94% → FAIL → maintainer-only.
    from githubtriage.nodes import draft as draft_module

    assert draft_module.REPRO_PUBLIC is False
    for status in ("reproduced", "not_reproduced"):
        assert "reproduce" not in draft(state(result(status)))["draft"]


@pytest.fixture
def public_sentence(monkeypatch):
    """The wording and its guards, as they'd work if an eval passed and
    switched the sentence back on — tested now so they don't rot meanwhile."""
    monkeypatch.setattr("githubtriage.nodes.draft.REPRO_PUBLIC", True)


pytestmark_public = pytest.mark.usefixtures("public_sentence")


@pytestmark_public
def test_verified_reproduction_adds_the_fixed_sentence():
    text = draft(state(result("reproduced")))["draft"]
    assert REPRO_MESSAGES["reproduced"].format(version="2.14.4") in text


@pytestmark_public
def test_verified_not_reproduced_asks_for_the_version():
    text = draft(state(result("not_reproduced")))["draft"]
    assert "couldn't reproduce this with pydantic 2.14.4" in text


@pytestmark_public
@pytest.mark.parametrize("status", ["inconclusive", "not_attempted"])
def test_unverified_outcomes_say_nothing_publicly(status):
    assert "reproduce" not in draft(state(result(status)))["draft"]


@pytestmark_public
def test_nothing_from_the_run_ever_reaches_the_public_draft():
    text = draft(state(result("reproduced")))["draft"]
    for leaked in ("evil.example", "@everyone", "User(address=None)", "model_type"):
        assert leaked not in text


@pytestmark_public
def test_an_unknown_version_is_never_written_publicly():
    # Defence in depth: the version comes from our record, but public text
    # only ever gets values from a closed set.
    text = draft(state(result("reproduced", version="9.9; @everyone")))["draft"]
    assert "reproduce" not in text and "@everyone" not in text


@pytestmark_public
def test_no_evidence_means_no_public_claim():
    assert (
        "reproduce" not in draft(state(result("reproduced", evidence=False)))["draft"]
    )


# --- the maintainer view: everything, cleaned ---


def test_review_has_the_checked_status_the_claim_and_the_evidence():
    review = build_repro_review(result())
    assert review.status == "reproduced" and "model_type" in review.reason
    assert review.claimed == "reproduced: It fails."
    assert (review.runs, review.turns, review.tokens) == (1, 2, 900)
    assert review.evidence_code.splitlines()[1] == "User(address=None)"  # lines kept
    assert ESC not in review.evidence_output


def test_clean_block_keeps_lines_but_drops_control_characters():
    rtl = chr(
        0x202E
    )  # a bidi override ("Trojan Source"), built so the source stays clean
    assert clean_block(f"a\n\tb{ESC}[1A\rc{rtl}d") == "a\n\tb[1Acd"


def test_approval_request_carries_it():
    assert build_approval_request(state(result())).repro.status == "reproduced"


def test_cli_prints_status_claim_and_evidence(capsys):
    cli._print_repro(build_repro_review(result()))
    out = capsys.readouterr().out
    assert "reproduction: reproduced" in out and "agent said: reproduced" in out
    assert "| User(address=None)" in out and "> ValidationError" in out
    assert ESC not in out


def test_page_escapes_the_evidence(monkeypatch):
    import contextlib

    import httpx
    from fastapi.testclient import TestClient
    from pydantic import SecretStr
    from test_approval_page import MAINTAINER, FakeGitHubLogin, log_in

    from githubtriage.checkpointing import (
        memory_checkpointer,
        new_thread_id,
        thread_config,
    )
    from githubtriage.config import settings
    from githubtriage.graph import build_graph
    from githubtriage.service import app as service_app

    monkeypatch.setattr(settings, "github_app_client_id", "Iv1.c")
    monkeypatch.setattr(settings, "github_app_client_secret", SecretStr("c"))
    monkeypatch.setattr(settings, "session_secret", SecretStr("s" * 40))
    monkeypatch.setattr("githubtriage.service.approval.can_approve", lambda r, l: True)
    hostile = result()
    hostile.evidence.stdout = "<script>alert(1)</script> model_type"
    saver = memory_checkpointer()
    graph = build_graph(checkpointer=saver)
    thread = new_thread_id("pydantic/pydantic", 1)
    graph.update_state(
        thread_config(thread),
        state(hostile).model_dump(),
        as_node="notify",
    )
    app = service_app.create_app(
        enqueue=lambda j: True,
        checkpointer_factory=lambda: contextlib.nullcontext(saver),
        list_recent_runs=lambda: [thread],
        github_transport=httpx.MockTransport(FakeGitHubLogin().handler),
    )
    with TestClient(app, follow_redirects=False) as c:
        log_in(c)
        page = c.get("/run", params={"id": thread}).text
    assert "Reproduction" in page and "<script>alert" not in page
    assert "&lt;script&gt;" in page
    assert MAINTAINER in page
