"""The agent nodes of the testing workflow.

Flow: load project -> generate tests -> execute -> (on failure) triage
      -> either regenerate tests with feedback (self-repair loop) or analyse -> suggest.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import TypedDict

from . import llm
from .config import get_settings
from .project_loader import load_project
from .sandbox import ExecutionResult, prepare_run_dir, run_tests, truncate_middle
from .schemas import TestPlan, TriageDecision


class AgentState(TypedDict, total=False):
    upload_path: str
    workspace_dir: str
    source_dir: str
    project_context: str
    project_files: list[str]
    skipped_files: list[str]
    attempt: int
    test_plan: dict | None
    feedback: str | None
    execution: dict | None
    execution_results: str
    triage: dict | None
    history: list[dict]
    report: str
    suggestions: str
    errors: list[str]


# --------------------------------------------------------------------------- prompts

def _shell_note(mode: str) -> str:
    if mode == "docker":
        return (
            "The command runs with `sh -c` inside a Docker image picked from the language "
            "(python:3.13-slim, node:22-slim, maven:3-eclipse-temurin-21, golang:1.23, ...)."
        )
    if sys.platform == "win32":
        return (
            "The command runs with cmd.exe on Windows: chain steps with `&&` and do not use "
            "bash-only syntax."
        )
    return "The command runs with /bin/sh: chain steps with `&&`."


def generator_system_prompt() -> str:
    mode = get_settings().sandbox_mode
    return f"""You are an expert software engineer and QA engineer. You write runnable unit tests
for an existing project.

Rules:
- The project's files already exist in the working directory exactly as listed (paths are
  relative to it). Never recreate or modify them: only add NEW test files and, if strictly
  necessary, new config/helper files that do not exist yet.
- Import the code under test from where it really lives in the project.
- Cover the main functionality, edge cases and error handling. Keep tests deterministic:
  no network calls, no sleeping, no unseeded randomness.
- Use the most standard framework for the language (pytest for Python, Jest for
  JavaScript/TypeScript, JUnit 5 with Maven for Java, `go test`, `cargo test`, ...).
- `run_command` is ONE non-interactive shell command, run from the project root, that installs
  any missing test dependencies and runs the tests, exiting non-zero when a test fails.
  {_shell_note(mode)}
- For Python, run tests with `python -m pytest -q` (install with `python -m pip install -q pytest`
  plus the project's requirements file if it has one).
- Tests should assert the behaviour the code is clearly meant to have. If the code has a bug,
  a failing test that exposes it is a good result: do not weaken assertions to make it pass."""


TRIAGE_SYSTEM = """You are a senior QA engineer triaging a failed automated test run.
Decide why it failed:
- fix_tests: the generated tests or the run command are at fault (syntax errors, wrong imports or
  paths, wrong API assumptions about the code, missing test dependency, bad command, test
  collection errors). The tests should be rewritten. Give precise feedback for the rewrite.
- source_bugs: the tests ran properly and failures expose genuine defects in the project code.
- environment: the toolchain or runtime is missing or broken (e.g. `node` or `mvn` not found,
  no network for installs) and rewriting tests cannot help.
Be strict: only choose fix_tests when the test suite itself is wrong."""

ANALYZER_SYSTEM = """You are a test analysis expert. Summarise a test run as a clear markdown report:
1. Overall status (one line, with an emoji: ✅ passed / ❌ failed / ⚠️ could not run).
2. A small table: tests passed, failed, errored, skipped. Take numbers from the logs only;
   write "unknown" when the logs do not say. Never invent numbers.
3. Each failing test with a one-line reason.
4. If there were several attempts, one sentence on how the test suite was self-repaired.
Be concise."""

SUGGESTIONS_SYSTEM = """You are a senior software developer and mentor. Based on the source code,
the generated tests and the test execution log, give actionable suggestions in markdown:
- For each real failure: the likely root cause in the source code and a concrete fix
  (with a short code snippet).
- If the run could not execute, explain how to set up the environment.
- Then up to five improvements to code quality, robustness or testability.
Be encouraging, specific and brief. Do not repeat the full source code."""


# --------------------------------------------------------------------------- helpers

def _plan_files_markdown(plan: dict | None) -> str:
    if not plan:
        return "(no test plan)"
    parts = []
    for f in plan.get("files", []):
        parts.append(f"--- {f['path']} ({f.get('purpose', 'test')}) ---\n{f['content']}")
    parts.append(f"run_command: {plan.get('run_command', '')}")
    return "\n\n".join(parts)


def _append_error(state: AgentState, message: str) -> list[str]:
    return [*state.get("errors", []), message]


# --------------------------------------------------------------------------- nodes

def load_project_node(state: AgentState) -> dict:
    """Agent 1: unpack the upload safely and build the source context for the LLM."""
    settings = get_settings()
    loaded = load_project(
        Path(state["upload_path"]),
        Path(state["workspace_dir"]),
        max_chars=settings.max_context_chars,
        max_file_bytes=settings.max_file_bytes,
    )
    errors = list(state.get("errors", []))
    if loaded.truncated:
        errors.append("Project is larger than MAX_CONTEXT_CHARS; some files were not analysed.")
    return {
        "source_dir": str(loaded.source_dir),
        "project_context": loaded.context,
        "project_files": loaded.included_files,
        "skipped_files": loaded.skipped_files,
        "attempt": 0,
        "history": [],
        "errors": errors,
    }


def generate_tests_node(state: AgentState) -> dict:
    """Agent 2: detect the language and write a test suite plus a run command."""
    attempt = state.get("attempt", 0) + 1
    human = f"Project source code:\n\n{state['project_context']}"
    if state.get("feedback"):
        human += (
            "\n\n=== Your previous test suite failed to run properly ===\n"
            f"{_plan_files_markdown(state.get('test_plan'))}\n\n"
            f"Execution log:\n{truncate_middle(state.get('execution_results', ''), 8000)}\n\n"
            f"Reviewer feedback:\n{state['feedback']}\n\n"
            "Write a corrected, complete test suite."
        )
    try:
        plan = llm.invoke_structured(generator_system_prompt(), human, TestPlan)
    except llm.LLMConfigError:
        raise
    except Exception as exc:  # keep the workflow alive and report the problem
        return {
            "attempt": attempt,
            "test_plan": None,
            "feedback": None,
            "errors": _append_error(state, f"Test generation (attempt {attempt}) failed: {exc}"),
        }
    return {"attempt": attempt, "test_plan": plan.model_dump(), "feedback": None}


def execute_tests_node(state: AgentState) -> dict:
    """Agent 3: copy the real project, add the generated tests and run them."""
    settings = get_settings()
    plan = state.get("test_plan")
    attempt = state.get("attempt", 1)

    if not plan:
        result = ExecutionResult(command="", exit_code=None, error="no test plan was generated")
    else:
        run_dir = Path(state["workspace_dir"]) / "runs" / f"attempt-{attempt}"
        parsed = TestPlan.model_validate(plan)
        warnings = prepare_run_dir(Path(state["source_dir"]), run_dir, parsed.files)
        result = run_tests(
            parsed.run_command,
            run_dir,
            timeout=settings.execution_timeout,
            mode=settings.sandbox_mode,
            language=parsed.language,
        )
        result.warnings = warnings + result.warnings
        if not settings.keep_artifacts:
            shutil.rmtree(run_dir, ignore_errors=True)

    entry = {
        "attempt": attempt,
        "exit_code": result.exit_code,
        "passed": result.passed,
        "timed_out": result.timed_out,
        "duration_seconds": round(result.duration_seconds, 2),
    }
    return {
        "execution": result.to_dict(),
        "execution_results": result.as_log(),
        "history": [*state.get("history", []), entry],
    }


def triage_node(state: AgentState) -> dict:
    """Agent 4: decide whether a failure is the tests' fault or a real bug."""
    human = (
        f"Project source code (may be truncated):\n{truncate_middle(state['project_context'], 40_000)}"
        f"\n\nGenerated tests:\n{_plan_files_markdown(state.get('test_plan'))}"
        f"\n\nExecution log:\n{truncate_middle(state.get('execution_results', ''), 15_000)}"
    )
    try:
        decision = llm.invoke_structured(TRIAGE_SYSTEM, human, TriageDecision, fast=True)
    except Exception as exc:
        triage = {"verdict": "unknown", "reasoning": f"Triage failed: {exc}", "feedback": ""}
    else:
        triage = decision.model_dump()

    history = [dict(h) for h in state.get("history", [])]
    if history:
        history[-1]["verdict"] = triage["verdict"]
    feedback = (triage.get("feedback") or triage["reasoning"]) if triage["verdict"] == "fix_tests" else None
    return {"triage": triage, "feedback": feedback, "history": history}


def analyze_report_node(state: AgentState) -> dict:
    """Agent 5: turn raw logs into a readable markdown report."""
    plan = state.get("test_plan") or {}
    human = (
        f"Language: {plan.get('language', 'unknown')}  Framework: {plan.get('framework', '')}\n"
        f"Attempt history: {json.dumps(state.get('history', []))}\n"
        f"Triage of the final run: {json.dumps(state.get('triage'))}\n"
        f"Workflow errors: {json.dumps(state.get('errors', []))}\n\n"
        f"Final execution log:\n{state.get('execution_results', '')}"
    )
    try:
        report = llm.invoke_text(ANALYZER_SYSTEM, human, fast=True)
    except Exception as exc:
        report = _fallback_report(state, exc)
    return {"report": report}


def generate_suggestions_node(state: AgentState) -> dict:
    """Agent 6: suggest fixes for failures and general improvements.

    Works from the raw log rather than the report, so it runs in parallel with Agent 5.
    """
    execution = state.get("execution") or {}
    if execution.get("passed"):
        return {
            "suggestions": "✅ All generated tests passed. No fixes needed: consider adding "
            "these tests to your repository and running them in CI."
        }
    human = (
        f"Source code:\n{state['project_context']}\n\n"
        f"Generated tests:\n{_plan_files_markdown(state.get('test_plan'))}\n\n"
        f"Triage: {json.dumps(state.get('triage'))}\n\n"
        f"Workflow errors: {json.dumps(state.get('errors', []))}\n\n"
        f"Execution log:\n{truncate_middle(state.get('execution_results', ''), 15_000)}"
    )
    try:
        suggestions = llm.invoke_text(SUGGESTIONS_SYSTEM, human, temperature=0.4, fast=True)
    except Exception as exc:
        suggestions = f"*Suggestions could not be generated: {exc}*"
    return {"suggestions": suggestions}


def _fallback_report(state: AgentState, exc: Exception) -> str:
    execution = state.get("execution") or {}
    status = "✅ Passed" if execution.get("passed") else "❌ Failed / did not run"
    return (
        f"**Status:** {status}\n\n"
        f"- Exit code: `{execution.get('exit_code')}`\n"
        f"- Attempts: {len(state.get('history', []))}\n\n"
        f"*(The LLM summary could not be generated: {exc})*"
    )
