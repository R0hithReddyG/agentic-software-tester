import sys

import pytest

from agentic_tester.sandbox import (
    UnsafePathError,
    prepare_run_dir,
    run_tests,
    safe_join,
    scrubbed_env,
    truncate_middle,
)
from agentic_tester.schemas import GeneratedFile

PY = f'"{sys.executable}"'


@pytest.mark.parametrize("bad", ["../x.py", "/etc/passwd", "C:/Windows/x.py", "a/../../x", ""])
def test_safe_join_rejects_escapes(tmp_path, bad):
    with pytest.raises(UnsafePathError):
        safe_join(tmp_path, bad)


def test_safe_join_accepts_nested_paths(tmp_path):
    assert safe_join(tmp_path, "tests/test_a.py") == (tmp_path / "tests" / "test_a.py").resolve()


def test_prepare_run_dir_never_overwrites_source(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    (source / "app.py").write_text("REAL = True\n")
    run_dir = tmp_path / "run"
    warnings = prepare_run_dir(source, run_dir, [
        GeneratedFile(path="app.py", content="REAL = False\n"),
        GeneratedFile(path="tests/test_app.py", content="def test_x():\n    pass\n"),
        GeneratedFile(path="../outside.py", content="x = 1\n"),
    ])
    assert (run_dir / "app.py").read_text() == "REAL = True\n"
    assert (run_dir / "tests" / "test_app.py").exists()
    assert not (tmp_path / "outside.py").exists()
    assert len(warnings) == 2


def test_run_tests_reports_exit_code_and_output(tmp_path):
    ok = run_tests(f"{PY} -c \"print('hello')\"", tmp_path, timeout=60)
    assert ok.passed and "hello" in ok.stdout
    bad = run_tests(f"{PY} -c \"import sys; sys.exit(3)\"", tmp_path, timeout=60)
    assert bad.exit_code == 3 and not bad.passed


def test_run_tests_times_out(tmp_path):
    result = run_tests(f"{PY} -c \"import time; time.sleep(30)\"", tmp_path, timeout=2)
    assert result.timed_out and not result.passed


def test_secrets_are_not_passed_to_test_code(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "secret")
    monkeypatch.setenv("GITHUB_TOKEN", "secret")
    env = scrubbed_env()
    assert "GOOGLE_API_KEY" not in env and "GITHUB_TOKEN" not in env
    assert "PATH" in env or "Path" in env


def test_plain_python_command_uses_the_apps_interpreter(tmp_path):
    result = run_tests('python -c "import sys; print(sys.executable)"', tmp_path, timeout=60)
    assert result.passed
    assert result.stdout.strip().lower() == sys.executable.lower()


def test_truncate_middle_keeps_head_and_tail():
    text = "A" * 100 + "B" * 100
    out = truncate_middle(text, limit=50)
    assert out.startswith("A") and out.endswith("B") and "omitted" in out


def test_colour_codes_are_stripped_and_colour_disabled(tmp_path):
    from agentic_tester.sandbox import clean_output

    assert clean_output("\x1b[32m.\x1b[0m\x1b[31mF\x1b[0m 1 failed") == ".F 1 failed"
    env = scrubbed_env()
    assert env["NO_COLOR"] == "1" and env["PY_COLORS"] == "0" and "FORCE_COLOR" not in env
