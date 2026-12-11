"""Collect the Markdown files of a checked-out repo, for indexing.

The input is a directory made by `extract_safely` (the default branch's tarball),
so paths are already known to stay inside it. Rules:
- *.md and *.markdown files, any case; regular files only (symlinks are skipped).
- Vendored directories are skipped, by whole path segment (same list as the diff filters).
- A file over `max_file_bytes`, or that isn't UTF-8, is skipped and logged.
- At most `max_files` files are kept, in walk order (sorted, each directory's
  files before its subdirectories); the rest are logged and left out.
"""

import logging
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from reviewer.diff.filters import VENDORED_DIRS

logger = logging.getLogger(__name__)

MARKDOWN_SUFFIXES = frozenset({".md", ".markdown"})


@dataclass(frozen=True, slots=True)
class DocLimits:
    max_file_bytes: int = 200_000
    max_files: int = 500
    max_chunks: int = 5_000


DEFAULT_DOC_LIMITS = DocLimits()


@dataclass(frozen=True, slots=True)
class Doc:
    path: str  # relative to the repo root, with "/" separators
    text: str


def collect_docs(root: Path, *, limits: DocLimits = DEFAULT_DOC_LIMITS) -> list[Doc]:
    """The repo's Markdown files under `root`, in a stable order."""
    docs: list[Doc] = []
    left_out = 0
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in VENDORED_DIRS)  # in place: os.walk won't enter the rest
        for name in sorted(filenames):
            if Path(name).suffix.lower() not in MARKDOWN_SUFFIXES:
                continue
            full = Path(directory, name)
            rel = full.relative_to(root).as_posix()
            if len(docs) >= limits.max_files:
                left_out += 1
                continue
            text = _read_doc(full, rel, limits.max_file_bytes)
            if text is not None:
                docs.append(Doc(rel, text))
    if left_out:
        logger.warning("Indexing only the first %d Markdown files; %d left out", limits.max_files, left_out)
    return docs


def _read_doc(full: Path, rel: str, max_bytes: int) -> str | None:
    info = full.lstat()
    if not stat.S_ISREG(info.st_mode):
        logger.info("Skipping %s: not a regular file", rel)
        return None
    if info.st_size > max_bytes:
        logger.info("Skipping %s: %d bytes, over the %d-byte limit", rel, info.st_size, max_bytes)
        return None
    try:
        return full.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        logger.info("Skipping %s: not UTF-8", rel)
        return None
