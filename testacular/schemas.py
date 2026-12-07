"""Pydantic models for the structured data the LLM agents must return."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, Field, field_validator


class GeneratedFile(BaseModel):
    path: str = Field(description="Path relative to the project root, using forward slashes.")
    content: str = Field(description="Full file content.")
    purpose: Literal["test", "config", "helper"] = "test"


class TestPlan(BaseModel):
    __test__: ClassVar[bool] = False  # stop pytest from collecting this as a test class

    language: str
    framework: str = ""
    summary: str = ""
    files: list[GeneratedFile]
    run_command: str

    @field_validator("files")
    @classmethod
    def _files_not_empty(cls, files: list[GeneratedFile]) -> list[GeneratedFile]:
        if not files:
            raise ValueError("at least one test file is required")
        return files

    @field_validator("run_command")
    @classmethod
    def _command_not_empty(cls, command: str) -> str:
        if not command.strip():
            raise ValueError("run_command must not be empty")
        return command.strip()


class TriageDecision(BaseModel):
    verdict: Literal["fix_tests", "source_bugs", "environment"] = Field(
        description=(
            "fix_tests: the generated tests or run command are broken; "
            "source_bugs: tests ran and found real defects in the project; "
            "environment: a missing toolchain or network problem that new tests cannot fix."
        )
    )
    reasoning: str
    feedback: str = Field(
        default="",
        description="When verdict is fix_tests: concrete instructions for the next attempt.",
    )
