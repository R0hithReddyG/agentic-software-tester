from fastapi.testclient import TestClient

from agentic_tester import main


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
    assert response.status_code == 200 and "Agentic Software Tester" in response.text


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


def test_stream_endpoint_sends_progress_then_result(monkeypatch):
    import json

    def fake_iter(upload_path, workspace_dir=None):
        yield {"type": "start", "step": "load_project", "label": "Reading", "elapsed": 0.0}
        yield {"type": "done", "step": "execute_tests", "label": "Running", "elapsed": 0.1,
               "state": fake_state(upload_path)}
        yield {"type": "result", "state": fake_state(upload_path)}

    monkeypatch.setattr(main, "iter_pipeline", fake_iter)
    client = TestClient(main.api)
    response = client.post("/test-project/stream", files={"file": ("a.py", b"x = 1\n")})
    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines() if line]
    assert [e["type"] for e in events] == ["start", "done", "result"]
    # The finished step brings its own report section, and the raw state is not sent.
    assert events[1]["stage"]["key"] == "test_execution" and "1 passed" in events[1]["stage"]["content"]
    assert "state" not in events[1]
    assert events[-1]["data"]["status"] == "passed"


def test_stream_endpoint_reports_errors_in_band(monkeypatch):
    import json

    from agentic_tester.project_loader import ProjectLoadError

    def failing_iter(upload_path, workspace_dir=None):
        raise ProjectLoadError("no readable source files found in the upload")
        yield  # pragma: no cover

    monkeypatch.setattr(main, "iter_pipeline", failing_iter)
    client = TestClient(main.api)
    response = client.post("/test-project/stream", files={"file": ("a.bin", b"\x00\x01")})
    events = [json.loads(line) for line in response.text.splitlines() if line]
    assert events == [{"type": "error", "detail": "no readable source files found in the upload"}]


def test_missing_key_is_rejected_before_upload(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY")
    client = TestClient(main.api)
    response = client.post("/test-project/stream", files={"file": ("a.py", b"x = 1\n")})
    assert response.status_code == 503
