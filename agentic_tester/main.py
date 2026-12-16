"""FastAPI server: upload a project, run the agentic workflow, get a report back."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from . import __version__
from .config import get_settings
from .graph import iter_pipeline, run_pipeline
from .llm import LLMConfigError
from .project_loader import ProjectLoadError
from .report import format_response

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_settings().work_dir.mkdir(parents=True, exist_ok=True)
    yield


settings = get_settings()
api = FastAPI(
    title="Agentic Software Tester API",
    description=(
        "Upload a zipped project or a single source file (any language). An agentic workflow "
        "generates unit tests, runs them, repairs broken tests, and analyses the results."
    ),
    version=__version__,
    lifespan=lifespan,
)
api.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@api.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@api.get("/health")
def health_check():
    current = get_settings()
    return {
        "status": "ok",
        "version": __version__,
        "model": current.llm_model,
        "sandbox_mode": current.sandbox_mode,
        "llm_provider": current.llm_provider,
        "llm_configured": bool(current.llm_api_key),
    }


def _save_upload(upload: UploadFile, destination: Path, max_bytes: int) -> None:
    written = 0
    with open(destination, "wb") as out:
        while chunk := upload.file.read(1024 * 1024):
            written += len(chunk)
            if written > max_bytes:
                raise HTTPException(status_code=413, detail="Upload is too large.")
            out.write(chunk)


def _accept_upload(file: UploadFile) -> tuple[str, Path, Path]:
    """Validate and save an upload. Returns (filename, session_dir, saved_path)."""
    current = get_settings()
    if not current.llm_api_key:
        raise HTTPException(
            status_code=503,
            detail="No LLM API key found. Copy .env.example to .env and set GOOGLE_API_KEY "
            "or OPENROUTER_API_KEY, then restart the server.",
        )
    # Never trust the client's filename: strip any directory components.
    filename = os.path.basename((file.filename or "").replace("\\", "/"))
    if not filename or "." not in filename:
        raise HTTPException(status_code=400, detail="Please upload a file with an extension.")

    session_dir = current.work_dir / uuid.uuid4().hex
    upload_dir = session_dir / "upload"
    upload_dir.mkdir(parents=True)
    upload_path = upload_dir / filename
    try:
        _save_upload(file, upload_path, current.max_upload_mb * 1024 * 1024)
    except BaseException:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise
    return filename, session_dir, upload_path


def _cleanup(session_dir: Path) -> None:
    if not get_settings().keep_artifacts:
        shutil.rmtree(session_dir, ignore_errors=True)


# Plain `def` endpoints run in FastAPI's thread pool, so the long-running workflow does not
# block the event loop (the original async endpoint froze the whole server during a run).
@api.post("/test-project/")
def test_project_endpoint(file: UploadFile = File(...)):
    """Upload a zipped project or a single code file; returns the full result when done."""
    filename, session_dir, upload_path = _accept_upload(file)
    try:
        final_state = run_pipeline(upload_path, workspace_dir=session_dir / "work")
        return format_response(final_state, filename)
    except ProjectLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        _cleanup(session_dir)


# Which report section each finished step fills in (triage adds its verdict to the run table).
STEP_STAGE = {
    "load_project": "project_analysis",
    "generate_tests": "test_generation",
    "execute_tests": "test_execution",
    "triage": "test_execution",
    "analyze": "analysis_report",
    "suggest": "suggestions",
}


@api.post("/test-project/stream")
def test_project_stream(file: UploadFile = File(...)):
    """Same as /test-project/, but streams progress as newline-delimited JSON.

    Lines look like {"type": "start" | "done", "step", "label", "elapsed"}; a "done" line also
    carries "stage" ({"key", "title", "content", "status"}) with that step's result, so it can be
    shown before the run ends. The last line is {"type": "result", "data": <same body as
    /test-project/>} or {"type": "error", "detail"}.
    """
    filename, session_dir, upload_path = _accept_upload(file)

    def events():
        try:
            for event in iter_pipeline(upload_path, workspace_dir=session_dir / "work"):
                if event["type"] == "result":
                    event = {"type": "result", "data": format_response(event["state"], filename)}
                elif "state" in event:
                    state = event.pop("state")
                    key = STEP_STAGE.get(event["step"])
                    if key:
                        stage = format_response(state, filename)["stages"][key]
                        event["stage"] = {"key": key, **stage}
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except (ProjectLoadError, LLMConfigError) as exc:
            yield json.dumps({"type": "error", "detail": str(exc)}) + "\n"
        except Exception as exc:  # the HTTP status is already sent; report in-band
            yield json.dumps({"type": "error", "detail": f"Unexpected error: {exc}"}) + "\n"
        finally:
            _cleanup(session_dir)

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def run() -> None:
    import uvicorn

    uvicorn.run(api, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    run()
