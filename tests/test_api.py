from fastapi.testclient import TestClient

from testacular import main


def fake_state(upload_path):
    return {
        "project_context": "--- File: a.py ---\nx = 1\n",
        "project_files": ["a.py"],
        "test_plan": {
            "language": "Python",
            "framework": "pytest",
            "files": [{"path": "test_a.py", "content": "def test(): pass", "purpose": "test"}],
            "run_command": "pytest",
        },
        "execution": {"passed": True, "exit_code": 0},
        "execution_results": "1 passed",
        "history": [{"attempt": 1, "exit_code": 0, "passed": True}],
        "report": "all good",
        "suggestions": "none",
        "errors": [],
    }


def test_health():
    client = TestClient(main.api)
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["llm_configured"] is True


def test_index_page_is_served():
    client = TestClient(main.api)
    response = client.get("/")
    assert response.status_code == 200 and "Mr. Testacular" in response.text


def test_upload_runs_pipeline_with_sanitised_filename(monkeypatch):
    seen = {}

    def fake_run(upload_path, workspace_dir=None):
        seen["path"] = upload_path
        return fake_state(upload_path)

    monkeypatch.setattr(main, "run_pipeline", fake_run)
    client = TestClient(main.api)
    response = client.post(
        "/test-project/", files={"file": ("../../evil/a.py", b"x = 1\n", "text/x-python")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "passed" and data["filename"] == "a.py"
    assert seen["path"].name == "a.py" and seen["path"].parent.name == "upload"


def test_upload_without_extension_is_rejected():
    client = TestClient(main.api)
    response = client.post("/test-project/", files={"file": ("Makefile", b"all:\n", "text/plain")})
    assert response.status_code == 400


def test_upload_size_limit(monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    client = TestClient(main.api)
    big = b"x" * (2 * 1024 * 1024)
    response = client.post("/test-project/", files={"file": ("big.py", big, "text/x-python")})
    assert response.status_code == 413
