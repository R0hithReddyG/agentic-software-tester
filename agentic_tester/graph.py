"""LangGraph wiring of the agents, including the self-repair loop."""

from __future__ import annotations

import shutil
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

from langgraph.graph import END, StateGraph

from .agents import (
    AgentState,
    analyze_report_node,
    execute_tests_node,
    generate_suggestions_node,
    generate_tests_node,
    load_project_node,
    triage_node,
)
from .config import get_settings

# Human-readable labels for progress events (the web UI shows these).
STEP_LABELS = {
    "load_project": "Reading the project",
    "generate_tests": "Writing tests",
    "execute_tests": "Running tests",
    "triage": "Checking why tests failed",
    "analyze": "Writing the report",
    "suggest": "Writing fix suggestions",
}


def route_after_execution(state: AgentState) -> str:
    execution = state.get("execution") or {}
    if execution.get("passed"):
        return "finish"
    # Nothing to triage if no plan was produced or the sandbox itself failed.
    if not state.get("test_plan") or execution.get("error"):
        return "finish"
    return "triage"


def route_after_triage(state: AgentState) -> str:
    triage = state.get("triage") or {}
    retries_left = state.get("attempt", 1) <= get_settings().max_fix_attempts
    if triage.get("verdict") == "fix_tests" and retries_left:
        return "generate_tests"
    return "finish"


def _finish(state: AgentState) -> dict:
    """No-op join point; the report and suggestion agents both start from here."""
    return {}


def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("load_project", load_project_node)
    workflow.add_node("generate_tests", generate_tests_node)
    workflow.add_node("execute_tests", execute_tests_node)
    workflow.add_node("triage", triage_node)
    workflow.add_node("finish", _finish)
    workflow.add_node("analyze", analyze_report_node)
    workflow.add_node("suggest", generate_suggestions_node)

    workflow.set_entry_point("load_project")
    workflow.add_edge("load_project", "generate_tests")
    workflow.add_edge("generate_tests", "execute_tests")
    workflow.add_conditional_edges(
        "execute_tests", route_after_execution, {"triage": "triage", "finish": "finish"}
    )
    workflow.add_conditional_edges(
        "triage", route_after_triage, {"generate_tests": "generate_tests", "finish": "finish"}
    )
    # Report and suggestions are independent, so they run in parallel.
    workflow.add_edge("finish", "analyze")
    workflow.add_edge("finish", "suggest")
    workflow.add_edge("analyze", END)
    workflow.add_edge("suggest", END)
    return workflow.compile()


agent_graph = build_graph()


def iter_pipeline(
    upload_path: str | Path, workspace_dir: str | Path | None = None
) -> Iterator[dict]:
    """Run the workflow, yielding progress events as each agent starts and finishes.

    Events: {"type": "start", "step", "label", "elapsed"}, {"type": "done", ..., "state": <state
    so far>} and finally {"type": "result", "state": <final state>}. A temporary workspace is
    created (and removed afterwards unless KEEP_ARTIFACTS=true) when `workspace_dir` is not given.
    """
    settings = get_settings()
    owns_workspace = workspace_dir is None
    workspace = Path(workspace_dir) if workspace_dir else settings.work_dir / uuid.uuid4().hex
    workspace.mkdir(parents=True, exist_ok=True)
    initial: AgentState = {
        "upload_path": str(Path(upload_path).resolve()),
        "workspace_dir": str(workspace),
        "errors": [],
    }
    # Each fix round costs 3 steps; leave generous head-room for the loop.
    config = {"recursion_limit": 20 + 3 * settings.max_fix_attempts}
    started = time.monotonic()
    state: AgentState = dict(initial)
    try:
        for chunk in agent_graph.stream(initial, config=config, stream_mode="tasks"):
            done = "result" in chunk
            if done:
                # The state has no reducers, so merging each step's output matches LangGraph's own.
                state.update(chunk["result"] or {})
            step = chunk.get("name")
            if step not in STEP_LABELS:
                continue
            event = {
                "type": "done" if done else "start",
                "step": step,
                "label": STEP_LABELS[step],
                "elapsed": round(time.monotonic() - started, 1),
            }
            if done:
                event["state"] = dict(state)
            yield event
        yield {"type": "result", "state": state}
    finally:
        if owns_workspace and not settings.keep_artifacts:
            shutil.rmtree(workspace, ignore_errors=True)


def run_pipeline(upload_path: str | Path, workspace_dir: str | Path | None = None) -> AgentState:
    """Run the whole workflow on a file, archive or directory and return the final state."""
    for event in iter_pipeline(upload_path, workspace_dir):
        if event["type"] == "result":
            return event["state"]
    raise RuntimeError("workflow ended without a result")
