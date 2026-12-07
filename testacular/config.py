"""Runtime settings, read from environment variables (and a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    google_api_key: str | None
    llm_model: str
    llm_max_retries: int
    sandbox_mode: str  # "local" or "docker"
    execution_timeout: int  # seconds per test run
    max_fix_attempts: int  # extra test-generation rounds after a broken test suite
    max_context_chars: int
    max_file_bytes: int
    max_upload_mb: int
    cors_origins: list[str]
    work_dir: Path
    keep_artifacts: bool


def get_settings() -> Settings:
    """Read settings fresh from the environment on every call (cheap, and test friendly)."""
    origins = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:8000")
    return Settings(
        google_api_key=os.getenv("GOOGLE_API_KEY") or None,
        llm_model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        llm_max_retries=_int("LLM_MAX_RETRIES", 4),
        sandbox_mode=os.getenv("SANDBOX_MODE", "local").strip().lower(),
        execution_timeout=_int("EXECUTION_TIMEOUT", 300),
        max_fix_attempts=_int("MAX_FIX_ATTEMPTS", 2),
        max_context_chars=_int("MAX_CONTEXT_CHARS", 120_000),
        max_file_bytes=_int("MAX_FILE_BYTES", 200_000),
        max_upload_mb=_int("MAX_UPLOAD_MB", 25),
        cors_origins=[o.strip() for o in origins.split(",") if o.strip()],
        work_dir=Path(os.getenv("WORK_DIR", Path.cwd() / ".testacular")).resolve(),
        keep_artifacts=_bool("KEEP_ARTIFACTS", False),
    )
