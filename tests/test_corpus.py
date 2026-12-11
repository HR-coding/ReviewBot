"""Tests for collecting a repo's Markdown files."""

import logging
from pathlib import Path

import pytest

from reviewer.rag.corpus import DocLimits, collect_docs


def write(root: Path, rel: str, content: str | bytes = "# Doc\n\nText.\n") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content)
    return path


def paths(root: Path, **limits: int) -> list[str]:
    return [d.path for d in collect_docs(root, limits=DocLimits(**limits))]


def test_collects_markdown_files_with_posix_paths_and_text(tmp_path: Path) -> None:
    write(tmp_path, "docs/guide.md", "# Guide\n")
    (doc,) = collect_docs(tmp_path)
    assert (doc.path, doc.text) == ("docs/guide.md", "# Guide\n")


def test_only_markdown_suffixes_any_case(tmp_path: Path) -> None:
    for name in ["a.md", "b.MD", "c.markdown", "d.txt", "e.py", "f.md.txt", "md"]:
        write(tmp_path, name)
    assert paths(tmp_path) == ["a.md", "b.MD", "c.markdown"]


def test_order_is_sorted_with_each_directorys_files_first(tmp_path: Path) -> None:
    for rel in ["z.md", "a/b.md", "a.md", "a/c/d.md", "b/a.md"]:
        write(tmp_path, rel)
    assert paths(tmp_path) == ["a.md", "z.md", "a/b.md", "a/c/d.md", "b/a.md"]


@pytest.mark.parametrize("vendored", ["node_modules", "vendor", ".venv", "third_party"])
def test_vendored_directories_are_skipped_at_any_depth(tmp_path: Path, vendored: str) -> None:
    write(tmp_path, f"{vendored}/pkg/README.md")
    write(tmp_path, f"web/{vendored}/README.md")
    write(tmp_path, f"docs/{vendored}-notes.md")  # a file name, not a directory segment
    assert paths(tmp_path) == [f"docs/{vendored}-notes.md"]


def test_symlinks_are_skipped(tmp_path: Path) -> None:
    target = write(tmp_path, "real.md")
    (tmp_path / "link.md").symlink_to(target)
    (tmp_path / "linked_dir").symlink_to(tmp_path / "real_dir", target_is_directory=True)
    write(tmp_path, "real_dir/inside.md")
    assert paths(tmp_path) == ["real.md", "real_dir/inside.md"]


def test_files_over_the_size_limit_are_skipped(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    write(tmp_path, "big.md", "x" * 101)
    write(tmp_path, "ok.md", "x" * 100)
    with caplog.at_level(logging.INFO):
        assert paths(tmp_path, max_file_bytes=100) == ["ok.md"]
    assert "big.md" in caplog.text


def test_non_utf8_files_are_skipped(tmp_path: Path) -> None:
    write(tmp_path, "latin1.md", "caf\xe9".encode("latin-1"))
    write(tmp_path, "ok.md", "café")
    assert paths(tmp_path) == ["ok.md"]


def test_file_count_limit_keeps_the_first_files_and_logs_the_rest(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    for i in range(5):
        write(tmp_path, f"{i}.md")
    with caplog.at_level(logging.WARNING):
        assert paths(tmp_path, max_files=3) == ["0.md", "1.md", "2.md"]
    assert "2 left out" in caplog.text


def test_empty_repo_has_no_docs(tmp_path: Path) -> None:
    write(tmp_path, "main.py", "print()")
    assert collect_docs(tmp_path) == []
