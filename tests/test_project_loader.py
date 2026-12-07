import io
import tarfile
import zipfile

import pytest

from agentic_tester.project_loader import ProjectLoadError, build_context, load_project


def make_zip(path, files):
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return path


def test_single_file_is_copied_and_read(tmp_path):
    src = tmp_path / "calc.py"
    src.write_text("def add(a, b):\n    return a + b\n")
    loaded = load_project(src, tmp_path / "ws", max_chars=10_000, max_file_bytes=10_000)
    assert (loaded.source_dir / "calc.py").exists()
    assert loaded.included_files == ["calc.py"]
    assert "--- File: calc.py ---" in loaded.context


def test_zip_uses_relative_paths_and_unwraps_top_folder(tmp_path):
    archive = make_zip(tmp_path / "p.zip", {
        "repo-main/src/app.py": "print('hi')\n",
        "repo-main/README.md": "# demo\n",
    })
    loaded = load_project(archive, tmp_path / "ws", max_chars=10_000, max_file_bytes=10_000)
    assert loaded.source_dir.name == "repo-main"
    assert "--- File: src/app.py ---" in loaded.context
    assert set(loaded.included_files) == {"src/app.py", "README.md"}


def test_zip_slip_is_rejected(tmp_path):
    archive = make_zip(tmp_path / "evil.zip", {"../../escape.py": "x = 1\n"})
    with pytest.raises(ProjectLoadError):
        load_project(archive, tmp_path / "ws", max_chars=10_000, max_file_bytes=10_000)
    assert not (tmp_path / "escape.py").exists()


def test_tar_traversal_is_rejected(tmp_path):
    archive = tmp_path / "evil.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        data = b"x = 1\n"
        info = tarfile.TarInfo("../escape.py")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(ProjectLoadError):
        load_project(archive, tmp_path / "ws", max_chars=10_000, max_file_bytes=10_000)


def test_binary_lockfiles_and_vendor_dirs_are_skipped(tmp_path):
    root = tmp_path / "proj"
    (root / "node_modules" / "lib").mkdir(parents=True)
    (root / "node_modules" / "lib" / "index.js").write_text("module.exports = 1;")
    (root / "logo.png").write_bytes(b"\x89PNG\x00\x00binary")
    (root / "package-lock.json").write_text("{}")
    (root / "index.js").write_text("module.exports = () => 42;")
    loaded = build_context(root, max_chars=10_000, max_file_bytes=10_000)
    assert loaded.included_files == ["index.js"]
    assert any("logo.png" in s for s in loaded.skipped_files)


def test_context_budget_truncates(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    for i in range(5):
        (root / f"m{i}.py").write_text("x = 1\n" * 50)
    loaded = build_context(root, max_chars=700, max_file_bytes=10_000)
    assert loaded.truncated
    assert 0 < len(loaded.included_files) < 5


def test_empty_project_raises(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "image.bin").write_bytes(b"\x00\x01\x02")
    with pytest.raises(ProjectLoadError):
        build_context(root, max_chars=10_000, max_file_bytes=10_000)
