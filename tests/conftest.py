import pytest


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    """Keep every test away from real API keys and the real work directory."""
    monkeypatch.setenv("WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("SANDBOX_MODE", "local")
    monkeypatch.setenv("EXECUTION_TIMEOUT", "120")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key-not-real")
    monkeypatch.delenv("KEEP_ARTIFACTS", raising=False)
    monkeypatch.delenv("MAX_FIX_ATTEMPTS", raising=False)
