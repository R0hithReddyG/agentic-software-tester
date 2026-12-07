"""LangGraph wiring of the agents, including the self-repair loop."""

from __future__ import annotations

import shutil
import uuid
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


def route_after_execution(state: AgentState) -> str:
    execution = state.get("execution") or {}
    if execution.get("passed"):
        return "analyze"
    # Nothing to triage if no plan was produced or the sandbox itself failed.
    if not state.get("test_plan") or execution.get("error"):
        return "analyze"
    return "triage"


def route_after_triage(state: AgentState) -> str:
    triage = state.get("triage") or {}
    retries_left = state.get("attempt", 1) <= get_settings().max_fix_attempts
    if triage.get("verdict") == "fix_tests" and retries_left:
        return "generate_tests"
    return "analyze"


def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("load_project", load_project_node)
    workflow.add_node("generate_tests", generate_tests_node)
    workflow.add_node("execute_tests", execute_tests_node)
    workflow.add_node("triage", triage_node)
    workflow.add_node("analyze", analyze_report_node)
    workflow.add_node("suggest", generate_suggestions_node)

    workflow.set_entry_point("load_project")
    workflow.add_edge("load_project", "generate_tests")
    workflow.add_edge("generate_tests", "execute_tests")
    workflow.add_conditional_edges(
        "execute_tests", route_after_execution, {"triage": "triage", "analyze": "analyze"}
    )
    workflow.add_conditional_edges(
        "triage", route_after_triage, {"generate_tests": "generate_tests", "analyze": "analyze"}
    )
    workflow.add_edge("analyze", "suggest")
    workflow.add_edge("suggest", END)
    return workflow.compile()


agent_graph = build_graph()


def run_pipeline(upload_path: str | Path, workspace_dir: str | Path | None = None) -> AgentState:
    """Run the whole workflow on a file, archive or directory and return the final state.

    A temporary workspace is created (and removed afterwards unless KEEP_ARTIFACTS=true).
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
    try:
        # Each fix round costs 3 nodes; leave generous head-room for the loop.
        limit = 20 + 3 * settings.max_fix_attempts
        return agent_graph.invoke(initial, config={"recursion_limit": limit})
    finally:
        if owns_workspace and not settings.keep_artifacts:
            shutil.rmtree(workspace, ignore_errors=True)
