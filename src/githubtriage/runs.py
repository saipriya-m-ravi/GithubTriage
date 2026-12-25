"""Starting a triage run — the one core every adapter calls (CLI, worker).

Kept here, not in the CLI, so the worker can't drift from what the CLI does:
cancel any draft of this issue still waiting, open a fresh run (thread), run
the graph until it pauses for approval.
"""

from importlib import metadata

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from githubtriage import repro_agent
from githubtriage.checkpointing import cancel_waiting_runs, new_thread_id, thread_config
from githubtriage.config import settings
from githubtriage.models import Provenance, TriageState
from githubtriage.nodes import answer as answer_node
from githubtriage.nodes import classify as classify_node
from githubtriage.nodes import completeness as completeness_node
from githubtriage.nodes import duplicates as duplicates_node
from githubtriage.observability import run_config


def run_config_for(repo: str, issue_number: int, thread: str, source: str) -> dict:
    """Tracing metadata + which run to save/resume.

    Both parts have a "metadata" key; they are MERGED — a plain {**a, **b}
    would let the thread's metadata silently replace the tracing metadata.
    """
    tracing = run_config(
        repo,
        issue_number,
        model=settings.groq_model,
        source=source,
        reasoning_effort=settings.groq_reasoning_effort,
    )
    thread_part = thread_config(thread)
    return {
        **tracing,
        **thread_part,
        "metadata": {**tracing["metadata"], **thread_part["metadata"]},
    }


def start_run(
    graph: CompiledStateGraph,
    saver: BaseCheckpointSaver,
    state: TriageState,
    *,
    source: str,
    trigger: str | None = None,
) -> tuple[str, TriageState, list[str]]:
    """Triage `state` in a new run. Returns (thread, result, cancelled threads).

    A newer triage replaces any draft of this issue still waiting for approval,
    so at most one draft per issue is ever waiting. A fresh thread per run:
    reusing one would carry the old run's state over.
    """
    thread = new_thread_id(state.repo, state.issue_number)
    cancelled = cancel_waiting_runs(
        graph, saver, state.repo, state.issue_number, superseded_by=thread
    )
    config = run_config_for(state.repo, state.issue_number, thread, source)
    # Recorded at the start: the versions in force when this run began.
    state = state.model_copy(update={"provenance": provenance(source, trigger)})
    result = TriageState.model_validate(graph.invoke(state, config=config))
    return thread, result, cancelled


def provenance(source: str, trigger: str | None = None) -> Provenance:
    """The model, prompt versions and app version a run uses right now."""
    return Provenance(
        model=settings.groq_model,
        reasoning_effort=settings.groq_reasoning_effort,
        prompts={
            "classify": classify_node.prompt_version(),
            "completeness": completeness_node.prompt_version(),
            "duplicates": duplicates_node.prompt_version(),
            "answer": answer_node.PROMPT_VERSION,
            "repro": repro_agent.PROMPT_VERSION,
        },
        app_version=app_version(),
        source=source,
        trigger=trigger,
    )


def app_version() -> str:
    try:
        return metadata.version("githubtriage")
    except metadata.PackageNotFoundError:  # running from a plain checkout
        return "unknown"
