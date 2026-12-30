"""Benchmark the whole pipeline on code with known bugs, using the model configured in .env.

    uv run python -m benchmarks.run

Every case runs twice: once with correct code and once with a bug. The final test suite is then
scored against ground truth by running it on BOTH versions, so the score does not rely on what the
model says about itself. Finished runs are saved in benchmarks/results.json and skipped next time,
so a run stopped by a rate limit can be continued. Delete that file to start again.
"""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

from agentic_tester.config import get_settings
from agentic_tester.graph import iter_pipeline
from agentic_tester.sandbox import prepare_run_dir, run_tests
from agentic_tester.schemas import TestPlan

from .cases import CASES, Case

RESULTS = Path(__file__).with_name("results.json")


def score_suite(plan: TestPlan, case: Case, source: str) -> dict[str, bool]:
    """Run a generated suite against `source`; return {test id: passed}."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        project, run_dir = Path(tmp, "project"), Path(tmp, "run")
        project.mkdir()
        (project / f"{case.name}.py").write_text(source, encoding="utf-8")
        prepare_run_dir(project, run_dir, plan.files)
        run_tests("python -m pytest -q --junitxml=report.xml", run_dir, timeout=120)
        report = run_dir / "report.xml"
        if not report.exists():
            return {}
        return {
            f"{t.get('classname')}::{t.get('name')}": t.find("failure") is None and t.find("error") is None
            for t in ET.parse(report).iter("testcase")
        }


def run_case(case: Case, buggy: bool) -> dict:
    steps: dict[str, float] = {}
    started: dict[str, float] = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        upload = Path(tmp, f"{case.name}.py")
        upload.write_text(case.buggy_source if buggy else case.source, encoding="utf-8")
        for event in iter_pipeline(upload):
            if event["type"] == "start":
                started[event["step"]] = event["elapsed"]
            elif event["type"] == "done":
                took = event["elapsed"] - started[event["step"]]
                steps[event["step"]] = round(steps.get(event["step"], 0) + took, 1)
                total = event["elapsed"]
            else:
                state = event["state"]

    if not state.get("test_plan"):
        raise RuntimeError(f"no tests generated: {state.get('errors')}")
    triage = state.get("triage") or {}
    if triage.get("verdict") == "unknown":  # the triage call itself failed, so there is no verdict to score
        raise RuntimeError(triage["reasoning"])
    plan = TestPlan.model_validate(state["test_plan"])
    on_correct = score_suite(plan, case, case.source)
    on_buggy = score_suite(plan, case, case.buggy_source)
    return {
        "case": case.name,
        "buggy": buggy,
        "seconds": total,
        "steps": steps,
        "attempts": state["attempt"],
        "verdict": "passed" if state["execution"]["passed"] else triage.get("verdict"),
        "tests": len(on_correct),
        "valid_tests": sum(on_correct.values()),
        # Ground truth: these tests pass on correct code and fail because of the bug.
        "tests_catching_bug": sum(ok and not on_buggy.get(t, True) for t, ok in on_correct.items()),
    }


def summarise(runs: list[dict]) -> str:
    buggy = [r for r in runs if r["buggy"]]
    clean = [r for r in runs if not r["buggy"]]
    tests, valid = sum(r["tests"] for r in runs), sum(r["valid_tests"] for r in runs)
    caught = sum(r["verdict"] == "source_bugs" and r["tests_catching_bug"] > 0 for r in buggy)
    alarms = sum(r["verdict"] == "source_bugs" for r in clean)
    seconds = [r["seconds"] for r in runs]
    generate = [r["steps"]["generate_tests"] for r in runs]
    rows = [
        ("Runs", f"{len(runs)} ({len(buggy)} with a bug, {len(clean)} correct)"),
        ("Bugs found and reported", f"{caught} of {len(buggy)}"),
        ("False alarms on correct code", f"{alarms} of {len(clean)}"),
        ("Tests generated", str(tests)),
        ("Valid tests (pass on correct code)", f"{valid} of {tests} ({valid / tests:.1%})"),
        ("Time per run, median (min–max)",
         f"{statistics.median(seconds):.0f} s ({min(seconds):.0f}–{max(seconds):.0f} s)"),
        ("Time writing tests, median", f"{statistics.median(generate):.0f} s"),
        ("Runs that needed a test rewrite", f"{sum(r['attempts'] > 1 for r in runs)} of {len(runs)}"),
    ]
    return "\n".join(["| Metric | Result |", "|---|---|", *(f"| {k} | {v} |" for k, v in rows)])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    model = get_settings().llm_model
    data = {"model": model, "runs": []}
    if RESULTS.exists():
        data = json.loads(RESULTS.read_text(encoding="utf-8"))
    if data["model"] != model:
        sys.exit(f"{RESULTS.name} holds results for {data['model']}; delete it to benchmark {model}.")
    done = {(r["case"], r["buggy"]) for r in data["runs"]}
    failed = 0
    for case in CASES:
        for buggy in (True, False):
            if (case.name, buggy) in done:
                continue
            try:
                result = run_case(case, buggy)
            except Exception as exc:  # e.g. a rate limit: keep what is finished, continue later
                failed += 1
                print(f"{case.name} buggy={buggy}: FAILED {exc}", flush=True)
                continue
            print(result, flush=True)
            data["runs"].append(result)
            data["date"] = date.today().isoformat()
            RESULTS.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nModel: {model}, unfinished runs: {failed}\n")
    if data["runs"]:
        print(summarise(data["runs"]))


if __name__ == "__main__":
    main()
