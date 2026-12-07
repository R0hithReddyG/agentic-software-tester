"""Command line entry point: `agentic-tester <path>` or `agentic-tester serve`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to a legacy code page that cannot print the report's emoji.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        prog="agentic-tester",
        description="Generate, run and analyse unit tests for a project with an AI agent.",
    )
    parser.add_argument("target", help="source file, archive (.zip/.tar.gz) or folder, or 'serve'")
    parser.add_argument("-o", "--output", help="write the markdown report to this file")
    parser.add_argument("--json", action="store_true", help="print the full JSON result instead")
    args = parser.parse_args(argv)

    if args.target == "serve":
        from .main import run

        run()
        return 0

    target = Path(args.target)
    if not target.exists():
        parser.error(f"{target} does not exist")

    from .graph import run_pipeline
    from .llm import LLMConfigError
    from .project_loader import ProjectLoadError
    from .report import format_response

    try:
        state = run_pipeline(target)
    except (LLMConfigError, ProjectLoadError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    result = format_response(state, target.name)
    if args.output:
        Path(args.output).write_text(result["full_markdown"], encoding="utf-8")
        print(f"Report written to {args.output}")
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif not args.output:
        print(result["full_markdown"])
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
