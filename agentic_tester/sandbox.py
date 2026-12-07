"""Prepare a run directory and execute the generated test command, locally or in Docker."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .schemas import GeneratedFile

MAX_OUTPUT_CHARS = 20_000
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_SECRET_RE = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", re.IGNORECASE)

DOCKER_IMAGES = {
    "python": "python:3.13-slim",
    "javascript": "node:22-slim",
    "typescript": "node:22-slim",
    "java": "maven:3-eclipse-temurin-21",
    "kotlin": "gradle:jdk21",
    "go": "golang:1.23",
    "rust": "rust:1-slim",
    "ruby": "ruby:3.3-slim",
    "php": "composer:2",
    "c#": "mcr.microsoft.com/dotnet/sdk:8.0",
    "csharp": "mcr.microsoft.com/dotnet/sdk:8.0",
    "c": "gcc:14",
    "c++": "gcc:14",
}
DEFAULT_DOCKER_IMAGE = "python:3.13-slim"
# Plain, non-interactive output from test tools (no colours, no pip upgrade notices).
QUIET_ENV = {
    "CI": "true",
    "NO_COLOR": "1",
    "PY_COLORS": "0",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
}


class UnsafePathError(ValueError):
    pass


@dataclass
class ExecutionResult:
    command: str
    exit_code: int | None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    duration_seconds: float = 0.0
    mode: str = "local"
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.exit_code == 0 and not self.timed_out and self.error is None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["passed"] = self.passed
        return data

    def as_log(self) -> str:
        lines = [
            f"$ {self.command}",
            f"exit code: {self.exit_code}" + (" (timed out)" if self.timed_out else ""),
            f"duration: {self.duration_seconds:.1f}s",
        ]
        if self.error:
            lines.append(f"error: {self.error}")
        if self.warnings:
            lines.append("warnings:\n" + "\n".join(f"  - {w}" for w in self.warnings))
        lines.append(f"\nSTDOUT:\n{self.stdout}\n\nSTDERR:\n{self.stderr}")
        return "\n".join(lines)


def truncate_middle(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Keep the head and the tail of long output; test summaries live at the end."""
    if len(text) <= limit:
        return text
    head = limit // 3
    tail = limit - head
    return f"{text[:head]}\n\n... [{len(text) - limit} characters omitted] ...\n\n{text[-tail:]}"


def clean_output(text: str) -> str:
    """Strip terminal colour codes and shorten very long output."""
    return truncate_middle(_ANSI_RE.sub("", text))


def safe_join(root: Path, relative: str) -> Path:
    """Resolve an LLM-provided path inside `root`, rejecting anything that escapes it."""
    rel = relative.replace("\\", "/").strip()
    if not rel or rel.startswith("/") or re.match(r"^[A-Za-z]:", rel):
        raise UnsafePathError(f"absolute or empty path not allowed: {relative!r}")
    target = (root / rel).resolve()
    if not target.is_relative_to(root.resolve()) or target == root.resolve():
        raise UnsafePathError(f"path escapes the project directory: {relative!r}")
    return target


def prepare_run_dir(source_dir: Path, run_dir: Path, files: list[GeneratedFile]) -> list[str]:
    """Copy the real project into `run_dir` and add the generated files.

    Generated files never overwrite the user's own source files, so tests always run
    against the code that was uploaded.
    """
    if run_dir.exists():
        shutil.rmtree(run_dir)
    shutil.copytree(source_dir, run_dir)

    warnings: list[str] = []
    for generated in files:
        try:
            target = safe_join(run_dir, generated.path)
        except UnsafePathError as exc:
            warnings.append(f"skipped {generated.path!r}: {exc}")
            continue
        if target.exists():
            warnings.append(f"skipped {generated.path!r}: would overwrite a project file")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(generated.content, encoding="utf-8", newline="\n")
    return warnings


def scrubbed_env() -> dict[str, str]:
    """Environment for untrusted test code, without API keys or other secrets."""
    env = {k: v for k, v in os.environ.items() if not _SECRET_RE.search(k)}
    # Put this app's own Python first on PATH, so `python` / `pip` in a generated command work
    # even when the system `python` is missing or is the Windows Store placeholder.
    path_key = next((k for k in env if k.upper() == "PATH"), "PATH")
    python_dir = str(Path(sys.executable).parent)
    env[path_key] = os.pathsep.join(p for p in (python_dir, env.get(path_key, "")) if p)
    env.pop("FORCE_COLOR", None)
    env.update(QUIET_ENV)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _run(args, *, shell: bool, cwd: Path, timeout: int, env: dict | None, on_timeout=None):
    popen_kwargs: dict = {}
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    start = time.monotonic()
    proc = subprocess.Popen(
        args,
        shell=shell,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        **popen_kwargs,
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        if on_timeout:
            on_timeout()
        _kill_tree(proc)
        stdout, stderr = proc.communicate()
    return proc.returncode, stdout or "", stderr or "", timed_out, time.monotonic() - start


def docker_image_for(language: str) -> str:
    return DOCKER_IMAGES.get(language.strip().lower(), DEFAULT_DOCKER_IMAGE)


def run_tests(command: str, run_dir: Path, timeout: int, mode: str = "local",
              language: str = "") -> ExecutionResult:
    if mode == "docker":
        return _run_in_docker(command, run_dir, timeout, language)

    try:
        code, out, err, timed_out, duration = _run(
            command, shell=True, cwd=run_dir, timeout=timeout, env=scrubbed_env()
        )
    except OSError as exc:
        return ExecutionResult(command=command, exit_code=None, error=str(exc), mode="local")
    return ExecutionResult(
        command=command,
        exit_code=code,
        stdout=clean_output(out),
        stderr=clean_output(err),
        timed_out=timed_out,
        duration_seconds=duration,
        mode="local",
    )


def _run_in_docker(command: str, run_dir: Path, timeout: int, language: str) -> ExecutionResult:
    if not shutil.which("docker"):
        return ExecutionResult(
            command=command, exit_code=None, mode="docker",
            error="SANDBOX_MODE=docker but the docker CLI was not found on PATH",
        )
    image = docker_image_for(language)
    name = f"agentic-tester-{uuid.uuid4().hex[:12]}"
    args = [
        "docker", "run", "--rm", "--name", name,
        "--memory", "2g", "--cpus", "2", "--pids-limit", "512",
        "--security-opt", "no-new-privileges",
        *[arg for k, v in QUIET_ENV.items() for arg in ("-e", f"{k}={v}")],
        "-v", f"{run_dir.resolve()}:/workspace", "-w", "/workspace",
        image, "sh", "-c", command,
    ]

    def stop_container():
        subprocess.run(["docker", "kill", name], capture_output=True, check=False)

    try:
        code, out, err, timed_out, duration = _run(
            args, shell=False, cwd=run_dir, timeout=timeout, env=None, on_timeout=stop_container
        )
    except OSError as exc:
        return ExecutionResult(command=command, exit_code=None, error=str(exc), mode="docker")
    return ExecutionResult(
        command=command,
        exit_code=code,
        stdout=clean_output(out),
        stderr=clean_output(err),
        timed_out=timed_out,
        duration_seconds=duration,
        mode=f"docker ({image})",
    )
