"""Slice 8 module 4: the R4 gate (plain code) and the node in the graph."""

from datetime import UTC, datetime

import pytest
from test_graph import COMPLETE, classified, make_input, run_graph

from githubtriage.config import settings
from githubtriage.models import (
    Completeness,
    FieldCheck,
    Issue,
    ReproAttempt,
    SubmittedVerdict,
    TriageState,
)
from githubtriage.nodes import repro as repro_node
from githubtriage.nodes.repro import gate, missing_packages, python_blocks

SNIPPET = """\
```python
from pydantic import BaseModel

class User(BaseModel):
    name: str

User(name=None)
```
"""


def state(body=SNIPPET, repo="pydantic/pydantic", repro_steps="ok"):
    ok = FieldCheck(status="ok", note="")
    return TriageState(
        repo=repo,
        issue_number=1,
        issue=Issue(title="t", body=body, author="a", updated_at=datetime.now(UTC)),
        completeness=Completeness(
            version=ok, repro_steps=FieldCheck(status=repro_steps, note=""), logs=ok
        ),
    )


# --- the gate: every "no" has a reason ---


def test_complete_pydantic_report_is_attempted():
    decision = gate(state())
    assert decision.attempt and "User(name=None)" in decision.snippet


def test_repo_the_sandbox_doesnt_fit():
    decision = gate(state(repo="numpy/numpy"))
    assert not decision.attempt and "numpy/numpy" in decision.reason


@pytest.mark.parametrize("status", ["missing", "vague"])
def test_incomplete_steps(status):
    decision = gate(state(repro_steps=status))
    assert not decision.attempt and status in decision.reason


def test_completeness_unknown():
    s = state().model_copy(update={"completeness": None})
    assert not gate(s).attempt


@pytest.mark.parametrize(
    "body",
    [
        "It crashes when I validate my model. Please fix!",  # no code at all
        "```\nThis is a log line, not code: ERROR [12] boom\n```",  # not Python
        "```python\nimport json\nprint(json.dumps({}))\n```",  # no pydantic
    ],
)
def test_no_runnable_pydantic_code(body):
    decision = gate(state(body=body))
    assert not decision.attempt and "no runnable pydantic code" in decision.reason


def test_snippet_needing_other_packages_is_stopped_before_any_llm_call():
    # The module 3 smoke case repro-v1 got wrong, caught here for free.
    body = (
        "```python\nimport httpx\nfrom pydantic import BaseModel\n"
        "class Repo(BaseModel):\n    full_name: str\n"
        "Repo.model_validate(httpx.get('https://x').json())\n```"
    )
    decision = gate(state(body=body))
    assert not decision.attempt and "httpx" in decision.reason


def test_stdlib_and_pydantics_own_packages_are_fine():
    code = (
        "import json, dataclasses\nfrom typing_extensions import Annotated\n"
        "from pydantic_core import PydanticUndefined\nimport pydantic.v1\n"
    )
    assert missing_packages(code) == set()
    assert missing_packages("import numpy as np\nfrom sqlalchemy import x") == {
        "numpy",
        "sqlalchemy",
    }


def test_prose_in_a_code_fence_is_not_code():
    assert python_blocks("```\nthis is: not python (at all)\n```") == []


# --- the node ---


def attempt(status="reproduced"):
    return ReproAttempt(
        verdict=SubmittedVerdict(status=status, evidence_run_id="r1", explanation="x"),
        runs=[],
        turns=2,
        tokens=100,
        stop_reason="verdict",
        prompt_version="repro-v2",
    )


@pytest.fixture
def r4_on(monkeypatch):
    monkeypatch.setattr(settings, "repro_enabled", True)
    calls = []

    def fake_reproduce(title, body):
        calls.append(title)
        return attempt()

    monkeypatch.setattr(repro_node, "reproduce", fake_reproduce)
    return calls


def test_switched_off_does_nothing(monkeypatch):
    monkeypatch.setattr(repro_node, "reproduce", lambda *a: pytest.fail("ran"))
    assert repro_node.repro(state()) == {}


def test_not_attempted_costs_no_agent_call(r4_on):
    out = repro_node.repro(state(repro_steps="missing"))
    assert out["repro"].status == "not_attempted" and r4_on == []


def test_unverified_claims_are_recorded_as_inconclusive(r4_on):
    # Until module 5 checks the evidence, "reproduced" is never stored as fact.
    result = repro_node.repro(state())["repro"]
    assert result.status == "inconclusive"
    assert "reproduced" in result.reason and "not yet verified" in result.reason
    assert result.attempt.verdict.status == "reproduced"  # kept for the check


def test_failure_never_blocks_triage(monkeypatch):
    monkeypatch.setattr(settings, "repro_enabled", True)

    def boom(*a):
        raise RuntimeError("docker down")

    monkeypatch.setattr(repro_node, "reproduce", boom)
    assert repro_node.repro(state()) == {"errors": ["repro: RuntimeError"]}


def test_demo_runs_skip_r4(r4_on):
    assert repro_node.repro(state(), {"configurable": {"demo": True}}) == {}
    assert r4_on == []


# --- routing in the graph ---


def test_bugs_go_through_r4_then_draft(use_fake_llm, r4_on):
    use_fake_llm(result=classified("bug"))
    use_fake_llm(result=COMPLETE)
    s = make_input(body=SNIPPET).model_copy(update={"repo": "pydantic/pydantic"})
    result = run_graph(s)
    assert result.repro is not None and result.draft
    assert len(r4_on) == 1


@pytest.mark.parametrize("issue_type", ["question", "feature", "docs"])
def test_other_types_never_reach_r4(use_fake_llm, r4_on, issue_type):
    use_fake_llm(result=classified(issue_type))
    result = run_graph(make_input(body=SNIPPET))
    assert result.repro is None and r4_on == []
