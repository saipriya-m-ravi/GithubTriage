from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from githubtriage.models import TriageState
from githubtriage.nodes.answer import answer
from githubtriage.nodes.approval import approval, notify, route_after_approval
from githubtriage.nodes.classify import classify
from githubtriage.nodes.completeness import completeness
from githubtriage.nodes.draft import draft
from githubtriage.nodes.duplicates import duplicates
from githubtriage.nodes.post import post, stale_check
from githubtriage.nodes.repro import repro


def join(state: TriageState) -> dict:
    """Fan-in point: runs once, after BOTH classify and duplicates have finished.
    Changes nothing; routing happens on the edge leaving it."""
    return {}


def route_after_classify(
    state: TriageState,
) -> Literal["completeness", "answer", "draft"]:
    """Bugs get a completeness check (DESIGN.md R3, decision 1); questions get a
    docs answer (R5, slice 6). Everything else goes straight to the draft.

    Routers only read the state and return the next node's name: no LLM calls,
    no side effects, same state -> same route. The Literal return type tells
    LangGraph every possible target (checked at compile time, drawn in diagrams).
    The answer node itself checks whether R5 is switched on, so the route
    depends on the state alone.
    """
    issue_type = state.classification.type if state.classification else None
    if issue_type == "bug":
        return "completeness"
    if issue_type == "question":
        return "answer"
    return "draft"  # default branch, including a missing classification


def route_after_stale_check(state: TriageState) -> Literal["post", "__end__"]:
    """A stale draft is discarded: end without posting (the maintainer re-triages)."""
    if state.stale_reason is None:
        return "post"
    return "__end__"


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """(R1 ∥ R2) -> join -> [completeness -> repro | answer] -> draft -> approval -> post.

    Fan-out: two edges from START run classify and duplicates in the same step.
    Fan-in: add_edge([...], "join") waits for BOTH. Plain edges into draft only
    look safe: when the branches finish in the same step draft runs once, but on
    the bug path (classify -> completeness is one step longer than duplicates)
    draft would run once per step a branch finishes in — twice (measured).
    Routing to completeness comes after the join, so draft always runs once.

    The approval node pauses with interrupt(), which needs a checkpointer to save
    the paused run: memory_checkpointer() in tests, sqlite_checkpointer() for the
    CLI, Postgres in production. Without one, the graph fails at approval.
    """
    builder = StateGraph(TriageState)
    builder.add_node("classify", classify)
    builder.add_node("duplicates", duplicates)
    builder.add_node("join", join)
    builder.add_node("completeness", completeness)
    builder.add_node("repro", repro)
    builder.add_node("answer", answer)
    builder.add_node("draft", draft)
    builder.add_node("notify", notify)
    builder.add_node("approval", approval)
    builder.add_node("stale_check", stale_check)
    builder.add_node("post", post)

    builder.add_edge(START, "classify")
    builder.add_edge(START, "duplicates")
    builder.add_edge(["classify", "duplicates"], "join")
    builder.add_conditional_edges("join", route_after_classify)
    # Bugs: completeness, then R4 (slice 8) — its gate reads completeness.
    builder.add_edge("completeness", "repro")
    builder.add_edge("repro", "draft")
    builder.add_edge("answer", "draft")
    builder.add_edge("draft", "notify")
    builder.add_edge("notify", "approval")
    builder.add_conditional_edges("approval", route_after_approval)
    builder.add_conditional_edges("stale_check", route_after_stale_check)
    builder.add_edge("post", END)
    return builder.compile(checkpointer=checkpointer)
