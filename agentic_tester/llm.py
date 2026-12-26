"""LLM access: model factory, response normalisation and robust structured output."""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from .config import get_settings

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class LLMConfigError(RuntimeError):
    """Raised when the LLM cannot be used (for example, no API key)."""


class StructuredOutputError(RuntimeError):
    """Raised when the LLM keeps returning output that does not match the schema."""


CALL_TIMEOUT = 180  # seconds per LLM request, so one stuck call cannot hold up a run forever


def get_chat_model(temperature: float = 0.0, *, fast: bool = False, json_mode: bool = False):
    """Build the chat model. `fast=True` turns the model's hidden "thinking" off.

    Thinking helps when writing tests, but for short summaries it only adds latency
    (measured: an analysis call went from ~18 s to ~2.5 s with thinking off).
    `json_mode=True` asks the provider to return a JSON object only.
    """
    settings = get_settings()
    if not settings.llm_api_key:
        raise LLMConfigError(
            "No LLM API key found. Copy .env.example to .env and set GOOGLE_API_KEY "
            "or OPENROUTER_API_KEY."
        )

    # max_retries gives exponential back-off on rate limits instead of fixed sleeps.
    if settings.llm_provider == "openrouter":
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(
            model=settings.llm_model,
            temperature=temperature,
            api_key=settings.llm_api_key,
            base_url=OPENROUTER_BASE_URL,
            max_retries=settings.llm_max_retries,
            timeout=CALL_TIMEOUT,
            default_headers={"X-Title": "Agentic Software Tester"},
            extra_body={"reasoning": {"enabled": False}} if fast else None,
        )
        return model.bind(response_format={"type": "json_object"}) if json_mode else model

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        temperature=temperature,
        api_key=settings.llm_api_key,
        max_retries=settings.llm_max_retries,
        timeout=CALL_TIMEOUT,
        **({"thinking_budget": 0} if fast else {}),
        **({"response_mime_type": "application/json"} if json_mode else {}),
    )


def _is_unsupported_option_error(exc: Exception) -> bool:
    if getattr(exc, "status_code", None) == 400:
        return True
    message = str(exc).lower()
    return any(word in message for word in ("reason", "think", "response_format", "json", "mime"))


def content_to_text(content) -> str:
    """Gemini can return either a string or a list of content parts; flatten both to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type", "text") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content)


def invoke_text(
    system: str,
    human: str,
    temperature: float = 0.0,
    *,
    fast: bool = False,
    json_mode: bool = False,
) -> str:
    """Send one system + human message pair and return the reply as plain text.

    Messages are built directly (not via prompt templates), so curly braces in user
    source code can never be mistaken for template variables.
    """
    messages = [SystemMessage(content=system), HumanMessage(content=human)]
    try:
        response = get_chat_model(temperature, fast=fast, json_mode=json_mode).invoke(messages)
    except Exception as exc:
        # Some models cannot switch thinking off or force JSON output: retry with defaults.
        if not (fast or json_mode) or not _is_unsupported_option_error(exc):
            raise
        response = get_chat_model(temperature).invoke(messages)
    return content_to_text(response.content).strip()


_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of an LLM reply (handles code fences and chatter)."""
    candidates = [m.group(1) for m in _FENCE_RE.finditer(text)] + [text]
    for candidate in candidates:
        candidate = candidate.strip()
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end <= start:
            continue
        try:
            value = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("no JSON object found in model output")


def invoke_structured[T: BaseModel](
    system: str,
    human: str,
    model_cls: type[T],
    temperature: float = 0.0,
    attempts: int = 3,
    *,
    fast: bool = False,
) -> T:
    """Ask for JSON matching `model_cls`; on a parse/validation error, retry with the error."""
    schema = json.dumps(model_cls.model_json_schema(), indent=2)
    system = (
        f"{system}\n\nRespond with a single JSON object only, no prose, matching this JSON "
        f"schema:\n{schema}"
    )
    prompt = human
    last_error: str | None = None
    for _ in range(max(1, attempts)):
        text = invoke_text(system, prompt, temperature, fast=fast, json_mode=True)
        try:
            return model_cls.model_validate(extract_json(text))
        except (ValueError, ValidationError) as exc:
            preview = " ".join(text[:200].split()) if text else "(empty reply)"
            last_error = f"{exc}; reply started with: {preview}"
            prompt = (
                f"{human}\n\nYour previous reply could not be used: {exc}\n"
                "Reply again with valid JSON that matches the schema exactly."
            )
    raise StructuredOutputError(f"model output did not match {model_cls.__name__}: {last_error}")
