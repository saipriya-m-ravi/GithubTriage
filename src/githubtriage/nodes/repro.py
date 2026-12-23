"""R4 in the graph: a rule gate, then the reproduction agent (slice 8 module 4).

    completeness ──► repro ──► draft        (bugs only: the graph routes them)

The gate is plain code — no LLM, no sandbox — and decides cheaply which bug
reports are worth an agent's time and tokens. Each "no" is `not_attempted`
with a reason the maintainer sees. Only these reach the agent:

1. a repo the sandbox fits (REPRO_REPOS — the image holds pydantic, so
   another project's snippet would run against the wrong library);
2. reproduction steps judged complete by R3 (status ok);
3. a Python code block that parses and uses pydantic;
4. imports the sandbox can satisfy: the standard library and pydantic's own
   packages. `import httpx` → not attempted, BEFORE any LLM call — the
   cheap second layer for the case repro-v1 got wrong (module 3: it invented
   network data instead of saying inconclusive).

Never blocks triage: Docker down or an LLM failure becomes an error line,
like R2 and R5. Skipped for demo runs (no Docker work for visitors).
"""

import ast
import logging
import re
import sys
from dataclasses import dataclass

from langchain_core.runnables import RunnableConfig

from githubtriage.config import settings
from githubtriage.models import ReproAttempt, ReproResult, TriageState
from githubtriage.repro_agent import reproduce
from githubtriage.run_flags import is_demo

logger = logging.getLogger(__name__)

# Fenced code blocks: ```python / ```py / ``` (no language).
CODE_BLOCK = re.compile(r"```[ \t]*(?:python|py|python3)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
# What the image has besides the standard library: pydantic and its dependencies.
SANDBOX_PACKAGES = {
    "pydantic",
    "pydantic_core",
    "typing_extensions",
    "annotated_types",
    "typing_inspection",
}


@dataclass(frozen=True)
class GateDecision:
    attempt: bool
    reason: str
    snippet: str | None = None


def python_blocks(body: str) -> list[str]:
    """Code blocks that are valid Python (prose in a ``` block isn't code)."""
    found = []
    for block in CODE_BLOCK.findall(body or ""):
        try:
            ast.parse(block)
        except SyntaxError:
            continue
        if block.strip():
            found.append(block)
    return found


def top_level_imports(code: str) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def missing_packages(code: str) -> set[str]:
    return {
        name
        for name in top_level_imports(code)
        if name not in sys.stdlib_module_names and name not in SANDBOX_PACKAGES
    }


def gate(state: TriageState) -> GateDecision:
    if state.repo.lower() not in settings.repro_repos:
        return GateDecision(
            False,
            f"the sandbox holds pydantic; {state.repo} isn't set up for reproduction",
        )
    completeness = state.completeness
    if completeness is None:
        return GateDecision(
            False, "the completeness check didn't run, so the steps are unknown"
        )
    if completeness.repro_steps.status != "ok":
        return GateDecision(
            False, f"reproduction steps are {completeness.repro_steps.status}"
        )
    blocks = python_blocks(state.issue.body)
    usable = [
        b for b in blocks if "pydantic" in top_level_imports(b) or "BaseModel" in b
    ]
    if not usable:
        return GateDecision(False, "no runnable pydantic code in the issue")
    snippet = max(usable, key=len)
    missing = missing_packages(snippet)
    if missing:
        return GateDecision(
            False,
            "needs packages the sandbox doesn't have: " + ", ".join(sorted(missing)),
        )
    return GateDecision(True, "complete bug report with a pydantic snippet", snippet)


def result_from_attempt(attempt: ReproAttempt) -> ReproResult:
    """Until the evidence check (module 5) exists, no verdict is trusted:
    every attempted outcome is recorded as inconclusive, with the agent's
    claim kept in `attempt` for the check to verify."""
    claimed = attempt.verdict.status if attempt.verdict else attempt.stop_reason
    return ReproResult(
        status="inconclusive",
        reason=f"agent claimed: {claimed} (not yet verified)",
        attempt=attempt,
    )


def repro(state: TriageState, config: RunnableConfig | None = None) -> dict:
    """Graph node (R4). Never blocks triage."""
    if not settings.repro_enabled or is_demo(config):
        return {}
    decision = gate(state)
    if not decision.attempt:
        logger.info(
            "repro not attempted for %s#%s: %s",
            state.repo,
            state.issue_number,
            decision.reason,
        )
        return {"repro": ReproResult(status="not_attempted", reason=decision.reason)}
    try:
        attempt = reproduce(state.issue.title, state.issue.body)
    except Exception as e:
        logger.exception(
            "Reproduction failed for %s#%s", state.repo, state.issue_number
        )
        return {"errors": [f"repro: {type(e).__name__}"]}
    return {"repro": result_from_attempt(attempt)}
