"""The benchmark is only meaningful if its bugs are real and its scoring is right."""

import pytest

from agentic_tester.schemas import GeneratedFile, TestPlan
from benchmarks import run
from benchmarks.cases import CASES
from benchmarks.run import score_suite


def _raises(func, *args):
    with pytest.raises(Exception):  # noqa: B017
        func(*args)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_bug_changes_behaviour(case):
    results = []
    for source in (case.source, case.buggy_source):
        namespace = {"_raises": _raises}
        exec(source, namespace)
        results.append(eval(case.probe, namespace))
    assert results == [True, False]


def test_score_suite_separates_correct_from_buggy():
    case = next(c for c in CASES if c.name == "paging")
    suite = (
        "from paging import page_count\n"
        "def test_exact(): assert page_count(20, 10) == 2\n"
        "def test_partial(): assert page_count(21, 10) == 3\n"
    )
    plan = TestPlan(
        language="python", framework="pytest", run_command="python -m pytest -q",
        files=[GeneratedFile(path="test_paging.py", content=suite)],
    )
    assert list(score_suite(plan, case, case.source).values()) == [True, True]
    assert list(score_suite(plan, case, case.buggy_source).values()) == [False, True]


def test_run_without_a_triage_verdict_is_not_scored(monkeypatch):
    # A rate limit during triage must not be recorded as "no false alarm".
    state = {"test_plan": {"files": []}, "triage": {"verdict": "unknown", "reasoning": "Triage failed: 429"}}
    monkeypatch.setattr(run, "iter_pipeline", lambda path: iter([{"type": "result", "state": state}]))
    with pytest.raises(RuntimeError, match="429"):
        run.run_case(CASES[0], buggy=False)
