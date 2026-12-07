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
    llm_provider: str  # "google" (Gemini API) or "openrouter"
    llm_api_key: str | None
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


DEFAULT_MODELS = {"google": "gemini-3.8-flash", "openrouter": "google/gemini-3.8-flash"}


def _resolve_provider() -> tuple[str, str | None]:
    """Pick the LLM provider and its key.

    LLM_PROVIDER wins when set. Otherwise an OPENROUTER_API_KEY selects OpenRouter, and an
    OpenRouter key (sk-or-...) pasted into GOOGLE_API_KEY by mistake is recognised too.
    """
    google_key = os.getenv("GOOGLE_API_KEY") or None
    openrouter_key = os.getenv("OPENROUTER_API_KEY") or None
    if google_key and google_key.startswith("sk-or-") and not openrouter_key:
        openrouter_key, google_key = google_key, None

    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if provider not in DEFAULT_MODELS:
        provider = "openrouter" if openrouter_key and not google_key else "google"
    return provider, (openrouter_key if provider == "openrouter" else google_key)


def get_settings() -> Settings:
    """Read settings fresh from the environment on every call (cheap, and test friendly)."""
    origins = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:8000")
    provider, api_key = _resolve_provider()
    return Settings(
        llm_provider=provider,
        llm_api_key=api_key,
        llm_model=os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider],
        llm_max_retries=_int("LLM_MAX_RETRIES", 4),
        sandbox_mode=os.getenv("SANDBOX_MODE", "local").strip().lower(),
        execution_timeout=_int("EXECUTION_TIMEOUT", 300),
        max_fix_attempts=_int("MAX_FIX_ATTEMPTS", 2),
        max_context_chars=_int("MAX_CONTEXT_CHARS", 120_000),
        max_file_bytes=_int("MAX_FILE_BYTES", 200_000),
        max_upload_mb=_int("MAX_UPLOAD_MB", 25),
        cors_origins=[o.strip() for o in origins.split(",") if o.strip()],
        work_dir=Path(os.getenv("WORK_DIR", Path.cwd() / ".agentic-tester")).resolve(),
        keep_artifacts=_bool("KEEP_ARTIFACTS", False),
    )
