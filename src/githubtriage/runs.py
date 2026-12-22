"""Starting a triage run — the one core every adapter calls (CLI, worker).

Kept here, not in the CLI, so the worker can't drift from what the CLI does:
cancel any draft of this issue still waiting, open a fresh run (thread), run
the graph until it pauses for approval.
"""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from githubtriage.checkpointing import cancel_waiting_runs, new_thread_id, thread_config
from githubtriage.config import settings
from githubtriage.models import TriageState
from githubtriage.observability import run_config


def run_config_for(repo: str, issue_number: int, thread: str, source: str) -> dict:
    """Tracing metadata + which run to save/resume."""
    return {
        **run_config(
            repo,
            issue_number,
            model=settings.groq_model,
            source=source,
            reasoning_effort=settings.groq_reasoning_effort,
        ),
        **thread_config(thread),
    }


def start_run(
    graph: CompiledStateGraph,
    saver: BaseCheckpointSaver,
    state: TriageState,
    *,
    source: str,
) -> tuple[str, TriageState, list[str]]:
    """Triage `state` in a new run. Returns (thread, result, cancelled threads).

    A newer triage replaces any draft of this issue still waiting for approval,
    so at most one draft per issue is ever waiting. A fresh thread per run:
    reusing one would carry the old run's state over.
    """
    cancelled = cancel_waiting_runs(graph, saver, state.repo, state.issue_number)
    thread = new_thread_id(state.repo, state.issue_number)
    config = run_config_for(state.repo, state.issue_number, thread, source)
    result = TriageState.model_validate(graph.invoke(state, config=config))
    return thread, result, cancelled
