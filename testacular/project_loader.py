"""Turn an upload (single file, archive or directory) into a workspace plus LLM context."""

from __future__ import annotations

import shutil
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", "env",
    ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".idea", ".vscode",
    "dist", "build", "target", "out", "bin", "obj", "coverage", ".next", ".gradle",
    "__MACOSX",
}
# Kept in the workspace (the project may need them) but not shown to the LLM.
CONTEXT_SKIP_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "uv.lock", "poetry.lock",
    "Pipfile.lock", "Cargo.lock", "composer.lock", "go.sum", ".DS_Store",
}
CONTEXT_SKIP_SUFFIXES = {".min.js", ".min.css", ".map", ".svg", ".lock"}

ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")
MAX_ARCHIVE_MEMBERS = 10_000
MAX_EXTRACTED_BYTES = 500 * 1024 * 1024


class ProjectLoadError(ValueError):
    pass


@dataclass
class LoadedProject:
    source_dir: Path
    context: str
    included_files: list[str] = field(default_factory=list)
    skipped_files: list[str] = field(default_factory=list)
    truncated: bool = False


def is_archive(path: Path) -> bool:
    return path.name.lower().endswith(ARCHIVE_SUFFIXES)


def _is_within(root: Path, target: Path) -> bool:
    return target.resolve().is_relative_to(root.resolve())


def safe_extract_zip(archive: Path, dest: Path) -> None:
    """Extract a zip, refusing path traversal ("zip slip"), symlinks and zip bombs."""
    with zipfile.ZipFile(archive) as zf:
        members = zf.infolist()
        if len(members) > MAX_ARCHIVE_MEMBERS:
            raise ProjectLoadError("archive has too many files")
        if sum(m.file_size for m in members) > MAX_EXTRACTED_BYTES:
            raise ProjectLoadError("archive is too large when extracted")
        for member in members:
            is_symlink = (member.external_attr >> 16) & 0o170000 == 0o120000
            if is_symlink:
                continue
            target = dest / member.filename
            if not _is_within(dest, target):
                raise ProjectLoadError(f"unsafe path in archive: {member.filename}")
            zf.extract(member, dest)


def safe_extract_tar(archive: Path, dest: Path) -> None:
    with tarfile.open(archive) as tf:
        members = tf.getmembers()
        if len(members) > MAX_ARCHIVE_MEMBERS:
            raise ProjectLoadError("archive has too many files")
        if sum(m.size for m in members) > MAX_EXTRACTED_BYTES:
            raise ProjectLoadError("archive is too large when extracted")
        # The "data" filter blocks absolute paths, traversal, links outside dest and devices.
        try:
            tf.extractall(dest, filter="data")
        except tarfile.FilterError as exc:
            raise ProjectLoadError(f"unsafe archive: {exc}") from exc


def _unwrap_single_folder(path: Path) -> Path:
    """GitHub-style zips contain one top-level folder; use it as the project root."""
    entries = [p for p in path.iterdir() if p.name not in SKIP_DIRS]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return path


def materialise_source(upload: Path, workspace: Path) -> Path:
    """Copy or extract the upload into `workspace/source` and return the project root."""
    source = workspace / "source"
    source.mkdir(parents=True, exist_ok=True)

    if upload.is_dir():
        shutil.copytree(
            upload, source, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*SKIP_DIRS)
        )
        return source

    if not upload.is_file():
        raise ProjectLoadError(f"no such file: {upload}")

    if upload.name.lower().endswith(".zip"):
        safe_extract_zip(upload, source)
        return _unwrap_single_folder(source)
    if is_archive(upload):
        safe_extract_tar(upload, source)
        return _unwrap_single_folder(source)

    shutil.copy2(upload, source / upload.name)
    return source


def _looks_binary(data: bytes) -> bool:
    return b"\x00" in data[:8192]


def iter_project_files(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in SKIP_DIRS for part in rel_parts[:-1]):
            continue
        yield path


def build_context(root: Path, max_chars: int, max_file_bytes: int) -> LoadedProject:
    """Concatenate readable source files (with relative paths) up to a character budget."""
    included: list[str] = []
    skipped: list[str] = []
    blocks: list[str] = []
    used = 0
    truncated = False

    for path in iter_project_files(root):
        rel = path.relative_to(root).as_posix()
        name = path.name.lower()
        if path.name in CONTEXT_SKIP_FILES or any(name.endswith(s) for s in CONTEXT_SKIP_SUFFIXES):
            skipped.append(rel)
            continue
        if path.stat().st_size > max_file_bytes:
            skipped.append(f"{rel} (too large)")
            continue
        data = path.read_bytes()
        if _looks_binary(data):
            skipped.append(f"{rel} (binary)")
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            skipped.append(f"{rel} (not UTF-8)")
            continue

        block = f"--- File: {rel} ---\n{text}\n"
        if used + len(block) > max_chars:
            truncated = True
            skipped.append(f"{rel} (context budget reached)")
            continue
        blocks.append(block)
        included.append(rel)
        used += len(block)

    if not included:
        raise ProjectLoadError("no readable source files found in the upload")

    tree = "\n".join(f"  {p}" for p in included)
    header = f"Project files ({len(included)}):\n{tree}\n\n"
    return LoadedProject(
        source_dir=root,
        context=header + "\n".join(blocks),
        included_files=included,
        skipped_files=skipped,
        truncated=truncated,
    )


def load_project(upload: Path, workspace: Path, max_chars: int, max_file_bytes: int) -> LoadedProject:
    root = materialise_source(Path(upload), Path(workspace))
    return build_context(root, max_chars=max_chars, max_file_bytes=max_file_bytes)
