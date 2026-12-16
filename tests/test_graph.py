"""End-to-end workflow tests with a scripted fake LLM and real test execution."""

import sys

import pytest

from agentic_tester import llm
from agentic_tester.graph import run_pipeline
from agentic_tester.report import format_response
from agentic_tester.schemas import TestPlan, TriageDecision

RUN = f'"{sys.executable}" -m pytest -q -p no:cacheprovider'
SOURCE = "def add(a, b):\n    return a + b\n\n\ndef div(a, b):\n    return a * b  # bug\n"

BROKEN_TESTS = "from calculator import add\n\ndef test_add(:\n    assert add(1, 2) == 3\n"
GOOD_TESTS = "from calc import add\n\ndef test_add():\n    assert add(1, 2) == 3\n"
BUG_FINDING_TESTS = (
    "from calc import add, div\n\n"
    "def test_add():\n    assert add(1, 2) == 3\n\n"
    "def test_div():\n    assert div(6, 3) == 2\n"
)


def plan(test_code):
    return TestPlan.model_validate({
        "language": "Python",
        "framework": "pytest",
        "files": [{"path": "tests/test_calc.py", "content": test_code}],
        "run_command": RUN,
    })


class FakeLLM:
    def __init__(self, plans, verdicts):
        self.plans = list(plans)
        self.verdicts = list(verdicts)
        self.text_calls = []

    def structured(self, system, human, model_cls, temperature=0.0, attempts=2, **kwargs):
        if model_cls is TestPlan:
            return self.plans.pop(0)
        if model_cls is TriageDecision:
            verdict = self.verdicts.pop(0)
            return TriageDecision(verdict=verdict, reasoning="r", feedback="fix the syntax")
        raise AssertionError(model_cls)

    def text(self, system, human, temperature=0.0, **kwargs):
        self.text_calls.append(system)
        return "LLM TEXT"


@pytest.fixture
def project(tmp_path):
    path = tmp_path / "calc.py"
    path.write_text(SOURCE)
    return path


def install(monkeypatch, fake):
    monkeypatch.setattr(llm, "invoke_structured", fake.structured)
    monkeypatch.setattr(llm, "invoke_text", fake.text)


def test_broken_tests_are_repaired_and_pass(monkeypatch, project):
    fake = FakeLLM([plan(BROKEN_TESTS), plan(GOOD_TESTS)], ["fix_tests"])
    install(monkeypatch, fake)

    state = run_pipeline(project)

    assert [h["passed"] for h in state["history"]] == [False, True]
    assert state["history"][0]["verdict"] == "fix_tests"
    assert state["execution"]["passed"]
    assert "All generated tests passed" in state["suggestions"]
    assert len(fake.text_calls) == 1  # only the report; no suggestions needed

    result = format_response(state, "calc.py")
    assert result["status"] == "passed" and result["attempts"] == 2


def test_real_bug_goes_straight_to_report(monkeypatch, project):
    fake = FakeLLM([plan(BUG_FINDING_TESTS)], ["source_bugs"])
    install(monkeypatch, fake)

    state = run_pipeline(project)

    assert len(state["history"]) == 1
    assert state["triage"]["verdict"] == "source_bugs"
    assert "1 failed" in state["execution_results"]
    assert state["suggestions"] == "LLM TEXT"
    assert format_response(state, "calc.py")["status"] == "failed"


def test_repair_loop_is_bounded(monkeypatch, project):
    monkeypatch.setenv("MAX_FIX_ATTEMPTS", "1")
    fake = FakeLLM([plan(BROKEN_TESTS), plan(BROKEN_TESTS)], ["fix_tests", "fix_tests"])
    install(monkeypatch, fake)

    state = run_pipeline(project)

    assert len(state["history"]) == 2
    assert not state["execution"]["passed"]


def test_generation_failure_is_reported_not_raised(monkeypatch, project):
    def boom(*args, **kwargs):
        raise llm.StructuredOutputError("garbage")

    monkeypatch.setattr(llm, "invoke_structured", boom)
    monkeypatch.setattr(llm, "invoke_text", lambda *a, **k: "LLM TEXT")

    state = run_pipeline(project)

    assert state["test_plan"] is None
    assert any("garbage" in e for e in state["errors"])
    assert format_response(state, "calc.py")["status"] == "failed"


def test_progress_events_and_parallel_finish(monkeypatch, project):
    from agentic_tester.graph import iter_pipeline

    fake = FakeLLM([plan(BUG_FINDING_TESTS)], ["source_bugs"])
    install(monkeypatch, fake)

    events = list(iter_pipeline(project))

    steps = [(e["type"], e["step"]) for e in events if e["type"] in ("start", "done")]
    assert steps[:2] == [("start", "load_project"), ("done", "load_project")]
    # Report and suggestions both start before either finishes: they run in parallel.
    tail = steps[-4:]
    assert {s for _, s in tail} == {"analyze", "suggest"}
    assert [t for t, _ in tail[:2]] == ["start", "start"]
    assert events[-1]["type"] == "result"
    final = events[-1]["state"]
    assert final["report"] == "LLM TEXT" and final["suggestions"] == "LLM TEXT"
    # Test results are available the moment the tests finish, before the report is written.
    ran = next(e for e in events if e["type"] == "done" and e["step"] == "execute_tests")
    assert "1 failed" in ran["state"]["execution_results"] and "report" not in ran["state"]


def test_summary_agents_use_fast_mode(monkeypatch, project):
    calls = []
    fake = FakeLLM([plan(BUG_FINDING_TESTS)], ["source_bugs"])

    def structured(system, human, model_cls, temperature=0.0, attempts=2, fast=False):
        calls.append((model_cls.__name__, fast))
        return fake.structured(system, human, model_cls)

    def text(system, human, temperature=0.0, fast=False):
        calls.append(("text", fast))
        return "LLM TEXT"

    monkeypatch.setattr(llm, "invoke_structured", structured)
    monkeypatch.setattr(llm, "invoke_text", text)
    run_pipeline(project)

    assert ("TestPlan", False) in calls  # test writing keeps full reasoning
    assert ("TriageDecision", True) in calls
    assert calls.count(("text", True)) == 2  # report + suggestions
