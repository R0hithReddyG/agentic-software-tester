# Agentic Software Tester

[![CI](https://github.com/R0hithReddyG/agentic-software-tester/actions/workflows/ci.yml/badge.svg)](https://github.com/R0hithReddyG/agentic-software-tester/actions/workflows/ci.yml)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Upload code. Get unit tests that were actually run, and an answer to the question that matters:
is the test wrong, or is the code wrong?**

An LLM workflow built with [LangGraph](https://github.com/langchain-ai/langgraph) that writes unit
tests, runs them, repairs its own broken tests, and reports real bugs with suggested fixes.

> **Benchmark on a free model:** 220 tests generated in 12 runs, 99.5% of them valid, 6 of 6 planted bugs
> found, no false alarms, 27 seconds per run (median). [How it was measured](#benchmark).

[Problem](#the-problem) · [Benchmark](#benchmark) · [Architecture](#architecture) ·
[Usage](#usage-guide) · [Screenshots](#screenshots) · [Security](#security) · [Limitations](#limitations)

## The problem

Asking an AI chat for unit tests is easy. Trusting them is not:

- **Nobody ran them.** Generated tests often have wrong imports or call functions that don't exist.
- **A red test is ambiguous.** Either the test is wrong or the code has a bug, and a person has to
  work out which.
- **Fixing them is manual.** You copy the error back into the chat, again and again.

This project closes that loop. It runs every suite against your real code, decides why a test
failed, rewrites its own broken tests (at most twice), and reports what is left as bugs in your code.

## Benchmark

Results with a **free** model (`nvidia/nemotron-3-ultra-550b-a55b:free` on OpenRouter) on a
Windows laptop:

| Metric | Result |
|---|---|
| Runs | 12 (6 with a bug, 6 correct) |
| Bugs found and reported | 6 of 6 |
| False alarms on correct code | 0 of 6 |
| Tests generated | 220 |
| Valid tests (pass on correct code) | 219 of 220 (99.5%) |
| Time per run, median (min–max) | 27 s (12–48 s) |
| Time writing tests, median | 14 s |
| Runs that needed a test rewrite | 2 of 12 |

**How it is measured.** Each case is a small documented Python module that runs twice: once correct and
once with a realistic, unmarked bug such as `>` instead of `>=`. The final test suite is then run
against *both* versions. A bug counts as found only if triage reports a source bug **and** at least one
test passes on the correct code but fails on the buggy code. The model never grades itself.

**Read it with care.** This is a small sample: six small, single-file Python modules, each run once per
version, and a model's answers vary between runs. An earlier version gave false alarms on two of these
modules, which led to a stricter triage step, so those two are not unseen data. Raw data:
[`benchmarks/results.json`](benchmarks/results.json).

Run it yourself (it skips finished runs; delete `results.json` to start again):

```bash
uv run python -m benchmarks.run
```

## Architecture

```mermaid
flowchart TB
    UI[Web page] --> API[FastAPI server]
    REST[REST clients] --> API
    CLI[Command line] --> P
    API <-->|upload in,<br/>live progress out| P

    subgraph P[LangGraph workflow, one shared state]
        direction LR
        A[Load project] --> B[Generate tests]
        B --> C[Execute tests]
        C -->|passed| E[Report and suggested fixes]
        C -->|failed| D{Triage}
        D -->|tests are broken,<br/>retries left| B
        D -->|real bug or<br/>environment problem| E
    end

    P --> LLM[Gemini or any OpenRouter model]
    P --> SB[Test runner: local or Docker]
```

Three LLM agents do the thinking; plain Python does everything that must be predictable.

| Step | Type | What it does |
|---|---|---|
| `load_project` | Python | Extracts `.zip` / `.tar.gz` uploads safely, skips `node_modules`, binaries and lock files. |
| `generate_tests` | **Agent 1** | Detects the language and framework, writes new test files and a run command. Gets feedback from triage on retries. |
| `execute_tests` | Python | Copies the project to a fresh folder, adds the tests and runs them with a timeout and without your API keys. |
| `triage` | **Agent 2** | Classifies a failure as `fix_tests`, `source_bugs` or `environment`, which decides the next step. |
| `analyze` | **Agent 3** | Writes the report and, when the run did not pass, the root cause and a suggested fix. |

Design choices:

- **The exit code decides pass or fail, not the model.** The model proposes; running the tests checks.
- **Your files are never changed.** Tests run in a copy, and generated files cannot overwrite yours.
- **The loop is bounded.** `MAX_FIX_ATTEMPTS` caps the rewrites, so cost and time stay predictable.
- **Model output is validated** with Pydantic, and a bad reply is sent back with the error.
- **Thinking is used where it matters.** Writing tests and triage use the model's full reasoning;
  the report runs with it switched off.
- **Results appear early.** Each section of the page is shown as soon as its step finishes.

## Usage guide

### Install

You need Python 3.13+, [uv](https://docs.astral.sh/uv/), and a
[Google AI Studio key](https://aistudio.google.com/apikey) or an
[OpenRouter key](https://openrouter.ai/keys) (OpenRouter has free models). To test a language other
than Python, also install its tools, for example Node.js for JavaScript.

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
newline-delimited JSON: one `start` / `done` event per step, then a final `result` event
with the same body. Each `done` event also carries that step's report section (`stage`), so the
web UI shows test results as soon as the tests finish instead of waiting for the whole run.

## Screenshots

A real run on a small `bank.py` with one unmarked bug: `transfer()` deposits before it withdraws, so a
failed transfer creates money.

**Upload a file and follow each step live**

![Live progress while the agents work](docs/screenshots/live-progress.jpg)

**Results at a glance: status, language, attempts and time per step**

![Results overview](docs/screenshots/results-overview.jpg)

**Real test run output**

![Test execution log](docs/screenshots/test-execution.jpg)

**Report: the root cause and a suggested fix**

![Report with root cause and suggested fix](docs/screenshots/analysis-report.jpg)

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

## Security

This tool **executes AI-generated code**. In `local` mode it runs on your machine with your user
permissions (API keys and other secrets are removed from its environment, and it has a timeout,
but that is not a sandbox). For code you do not trust, or if you expose the server to others,
use `SANDBOX_MODE=docker`: each run happens in a throw-away container with CPU, memory and
process limits. The server listens on `127.0.0.1` by default; do not put it on the public
internet without authentication.

**Your code is sent to the model provider** (Google, or OpenRouter and the company that hosts the
model). Some free models may keep prompts or train on them, so do not upload private or company code
without checking the provider's data policy.

## Limitations

- **Triage is a judgement, not proof.** The model can call a bad test a bug, or the reverse.
- **Suggested fixes are not applied or tested.** Review them like any other suggestion.
- **Only Python is benchmarked.** Other languages depend on the model and on the installed tools.
- **Docker mode has not been tested end to end yet.** Bug reports are welcome.
- **It is a single-user tool.** There is no login, job queue or saved history.

## Development

```bash
uv sync
uv run pytest        # unit + end-to-end tests with a scripted fake LLM (no API key needed)
uv run ruff check .
```

```
agentic_tester/
  agents.py          # the workflow steps and the three agents' prompts
  graph.py           # LangGraph wiring, routing and the self-repair loop
  project_loader.py  # safe archive extraction and context building
  sandbox.py         # run folder preparation and local / Docker execution
  llm.py             # Gemini / OpenRouter client, retries, robust JSON parsing
  schemas.py         # Pydantic models for LLM output
  report.py          # markdown / JSON formatting
  main.py            # FastAPI server
  cli.py             # command line
  static/index.html  # web UI
tests/               # unit and end-to-end tests
benchmarks/          # benchmark cases, runner and saved results
```

## Contributing

Issues and pull requests are welcome. Useful places to start: a new case in
[`benchmarks/cases.py`](benchmarks/cases.py), benchmark results for another model, or a language
other than Python.

## License

[MIT](LICENSE)
