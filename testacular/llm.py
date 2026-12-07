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


def get_chat_model(temperature: float = 0.0):
    settings = get_settings()
    if not settings.llm_api_key:
        raise LLMConfigError(
            "No LLM API key found. Copy .env.example to .env and set GOOGLE_API_KEY "
            "or OPENROUTER_API_KEY."
        )

    # max_retries gives exponential back-off on rate limits instead of fixed sleeps.
    if settings.llm_provider == "openrouter":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.llm_model,
            temperature=temperature,
            api_key=settings.llm_api_key,
            base_url=OPENROUTER_BASE_URL,
            max_retries=settings.llm_max_retries,
            default_headers={"X-Title": "Mr. Testacular"},
        )

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        temperature=temperature,
        api_key=settings.llm_api_key,
        max_retries=settings.llm_max_retries,
    )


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


def invoke_text(system: str, human: str, temperature: float = 0.0) -> str:
    """Send one system + human message pair and return the reply as plain text.

    Messages are built directly (not via prompt templates), so curly braces in user
    source code can never be mistaken for template variables.
    """
    model = get_chat_model(temperature)
    response = model.invoke([SystemMessage(content=system), HumanMessage(content=human)])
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
    attempts: int = 2,
) -> T:
    """Ask for JSON matching `model_cls`; on a parse/validation error, retry with the error."""
    schema = json.dumps(model_cls.model_json_schema(), indent=2)
    system = (
        f"{system}\n\nRespond with a single JSON object only, no prose, matching this JSON "
        f"schema:\n{schema}"
    )
    prompt = human
    last_error: Exception | None = None
    for _ in range(max(1, attempts)):
        text = invoke_text(system, prompt, temperature)
        try:
            return model_cls.model_validate(extract_json(text))
        except (ValueError, ValidationError) as exc:
            last_error = exc
            prompt = (
                f"{human}\n\nYour previous reply could not be used: {exc}\n"
                "Reply again with valid JSON that matches the schema exactly."
            )
    raise StructuredOutputError(f"model output did not match {model_cls.__name__}: {last_error}")
