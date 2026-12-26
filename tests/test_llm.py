import pytest

from agentic_tester import llm
from agentic_tester.schemas import TestPlan


def test_extract_json_from_fenced_block():
    text = 'Sure!\n```json\n{"a": 1, "b": "{braces}"}\n```\nDone.'
    assert llm.extract_json(text) == {"a": 1, "b": "{braces}"}


def test_extract_json_from_plain_text():
    assert llm.extract_json('prefix {"x": [1, 2]} suffix') == {"x": [1, 2]}


def test_extract_json_raises_without_object():
    with pytest.raises(ValueError):
        llm.extract_json("no json here")


def test_content_to_text_handles_part_lists():
    parts = [{"type": "text", "text": "hello "}, {"type": "thinking", "thinking": "x"}, "world"]
    assert llm.content_to_text(parts) == "hello world"


def test_invoke_structured_retries_after_bad_output(monkeypatch):
    replies = iter([
        "not json at all",
        '{"language": "Python", "files": [{"path": "test_a.py", "content": "x"}],'
        ' "run_command": "pytest"}',
    ])
    prompts = []

    def fake_invoke_text(system, human, temperature=0.0, **kwargs):
        prompts.append(human)
        return next(replies)

    monkeypatch.setattr(llm, "invoke_text", fake_invoke_text)
    plan = llm.invoke_structured("sys", "human", TestPlan)
    assert plan.language == "Python"
    assert "could not be used" in prompts[1]


def test_openrouter_key_selects_openrouter(monkeypatch):
    from langchain_openai import ChatOpenAI

    monkeypatch.delenv("GOOGLE_API_KEY")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test")
    model = llm.get_chat_model()
    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "google/gemini-3.8-flash"
    assert str(model.openai_api_base).startswith("https://openrouter.ai")


def test_openrouter_key_in_google_variable_is_recognised(monkeypatch):
    from agentic_tester.config import get_settings

    monkeypatch.setenv("GOOGLE_API_KEY", "sk-or-v1-test")
    settings = get_settings()
    assert settings.llm_provider == "openrouter" and settings.llm_api_key == "sk-or-v1-test"


def test_google_key_selects_gemini():
    from langchain_google_genai import ChatGoogleGenerativeAI

    assert isinstance(llm.get_chat_model(), ChatGoogleGenerativeAI)


def test_missing_api_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY")
    with pytest.raises(llm.LLMConfigError):
        llm.get_chat_model()


@pytest.mark.parametrize("key", ["AIza-test", "sk-or-v1-test"])
def test_llm_calls_have_a_time_limit(monkeypatch, key):
    monkeypatch.setenv("GOOGLE_API_KEY", key)
    model = llm.get_chat_model()
    # The two providers' classes name the setting differently.
    timeout = model.request_timeout if key.startswith("sk-or-") else model.timeout
    assert timeout == llm.CALL_TIMEOUT
