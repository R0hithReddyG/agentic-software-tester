# Agentic Software Tester

Upload a source file or a zipped project in **any language**. A team of AI agents, wired together
with [LangGraph](https://github.com/langchain-ai/langgraph) and powered by Google Gemini
(directly or through [OpenRouter](https://openrouter.ai)):

1. **reads** the project safely,
2. **writes** a unit-test suite and the command to run it,
3. **runs** the tests against your real code (locally or in a Docker sandbox),
4. **triages** failures: are the tests broken, or did they find a real bug?
5. **repairs** its own broken tests and tries again (bounded loop),
6. **reports** the results in markdown and **suggests fixes** for real bugs.

Use it from the browser, the REST API, or the command line.

## Screenshots

The example below tests a small `calculator.py` whose `divide()` function multiplies instead of
dividing.

**Upload a file and follow each agent step live**

![Live progress while the agents work](docs/screenshots/live-progress.jpg)

**Results at a glance: status, language, attempts and time per step**

![Results overview](docs/screenshots/results-overview.jpg)

**Generated test suite**

![Generated pytest test suite](docs/screenshots/generated-tests.jpg)

**Real test run output**

![Test execution log](docs/screenshots/test-execution.jpg)

**Analysis report: counts and failing tests**

![Analysis report](docs/screenshots/analysis-report.jpg)

**Root cause and fix suggestions**

![Fix suggestions](docs/screenshots/fix-suggestions.jpg)

## How it works

```mermaid
flowchart LR
    A[Load project] --> B[Generate tests]
    B --> C[Execute tests]
    C -->|passed| G((Finish))
    C -->|failed| D{Triage}
    D -->|tests are broken<br/>and retries left| B
    D -->|real bugs / environment| G
    G --> E[Analyze report]
    G --> F[Suggest fixes]
```

The report and suggestion agents run in parallel.

| Agent | What it does |
|---|---|
| `load_project` | Extracts `.zip` / `.tar.gz` uploads safely, skips `node_modules`, binaries and lock files, builds a context with relative paths. |
| `generate_tests` | Detects the language and framework, writes only *new* test files and a run command. Gets feedback from the triage agent on retries. |
| `execute_tests` | Copies the project into a fresh run folder, adds the tests, runs the command with a timeout and without your API keys in the environment. |
| `triage` | Classifies a failure as `fix_tests`, `source_bugs` or `environment`. |
| `analyze` | Summarises passed / failed / errored counts and failing tests. |
| `suggest` | Explains root causes of real bugs with concrete fixes and code-quality tips. |

## Quick start

Requirements: Python 3.13+, [uv](https://docs.astral.sh/uv/), a
[Google AI Studio API key](https://aistudio.google.com/apikey) or an
[OpenRouter key](https://openrouter.ai/keys), and the toolchain of the
language you want to test (for example Node.js for JavaScript), unless you use Docker mode.

```bash
git clone https://github.com/R0hithReddyG/agentic-software-tester.git
cd agentic-software-tester
uv sync
cp .env.example .env        # then put GOOGLE_API_KEY or OPENROUTER_API_KEY in .env
```

### Web UI

```bash
uv run agentic-tester serve
```

Open http://127.0.0.1:8000, choose a file or `.zip`, and click **Run tests**.

### Command line

```bash
uv run agentic-tester path/to/project.zip            # print the report
uv run agentic-tester path/to/folder -o report.md    # save it
uv run agentic-tester calc.py --json                 # full JSON result
```

The CLI exits with `0` when all generated tests pass and `1` otherwise.

### REST API

```bash
curl -F "file=@calc.py" http://127.0.0.1:8000/test-project/
```

Interactive docs: http://127.0.0.1:8000/docs. The response contains `status`, `language`,
`attempts`, a `stages` object (one markdown block per stage) and `full_markdown`.

For live progress, `POST /test-project/stream` takes the same upload and returns
newline-delimited JSON: one `start` / `done` event per agent step, then a final `result` event
with the same body. Each `done` event also carries that step's report section (`stage`), so the
web UI shows test results as soon as the tests finish instead of waiting for the whole run.

## Configuration

All settings are environment variables (see [`.env.example`](.env.example)).

| Variable | Default | Meaning |
|---|---|---|
| `GOOGLE_API_KEY` | – | Gemini API key (this or the next one is required) |
| `OPENROUTER_API_KEY` | – | OpenRouter key; any OpenRouter model can then be used |
| `LLM_PROVIDER` | from the key | `google` or `openrouter` |
| `LLM_MODEL` | `gemini-3.8-flash` / `google/gemini-3.8-flash` | Model used by all agents |
| `SANDBOX_MODE` | `local` | `local` or `docker` |
| `EXECUTION_TIMEOUT` | `300` | Seconds per test run |
| `MAX_FIX_ATTEMPTS` | `2` | Times the agent may rewrite a broken test suite |
| `MAX_UPLOAD_MB` | `25` | Upload size limit |
| `KEEP_ARTIFACTS` | `false` | Keep run folders in `.agentic-tester/` for debugging |

## ⚠️ Security

This tool **executes AI-generated code**. In `local` mode it runs on your machine with your user
permissions (API keys and other secrets are removed from its environment, and it has a timeout,
but that is not a sandbox). For code you do not trust, or if you expose the server to others,
use `SANDBOX_MODE=docker`: each run happens in a throw-away container with CPU, memory and
process limits. The server listens on `127.0.0.1` by default; do not put it on the public
internet without authentication.

## Development

```bash
uv sync
uv run pytest        # unit + end-to-end tests with a scripted fake LLM (no API key needed)
uv run ruff check .
```

```
agentic_tester/
  agents.py          # the six agent nodes and their prompts
  graph.py           # LangGraph wiring, routing and the self-repair loop
  project_loader.py  # safe archive extraction and context building
  sandbox.py         # run folder preparation and local / Docker execution
  llm.py             # Gemini / OpenRouter client, retries, robust JSON parsing
  schemas.py         # Pydantic models for LLM output
  report.py          # markdown / JSON formatting
  main.py            # FastAPI server
  cli.py             # command line
  static/index.html  # web UI
tests/
```

## What changed from v0.1

- **Tests run against your real code.** v0.1 asked the LLM to re-type the source files, so it
  could test a different program than the one uploaded. Generated files can no longer overwrite
  project files.
- **Self-repair loop.** A triage agent tells broken tests apart from real bugs and sends broken
  suites back for a rewrite, up to `MAX_FIX_ATTEMPTS` times.
- **Safety.** Zip-slip and tar traversal protection, zip-bomb limits, path checks on generated
  files, secrets stripped from the test environment, process-tree kill on timeout, optional
  Docker sandbox, upload size limit, sanitised upload filenames.
- **Reliability.** Structured output validated with Pydantic (with a retry on bad JSON) instead
  of `lstrip("```json")`; LLM retries with back-off instead of fixed 10 s sleeps; curly braces
  in source code no longer break the prompt template; failures in one agent produce a report
  instead of a crash.
- **Server.** The workflow no longer blocks the event loop; real analysis timestamp; configurable
  model and CORS; `/health` reports configuration.
- **Speed.** About 2.5× faster end to end (≈110 s → ≈40 s on a small file with a free model):
  the summary agents run with the model's hidden "thinking" switched off, and the report and
  suggestion agents run in parallel. The web UI shows each step live.
- **New:** web UI, CLI, test suite, CI on Linux and Windows.

## License

[MIT](LICENSE)
