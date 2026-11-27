"""Run ONE bot-written repro test against a PR's code, inside a locked-down container.

    run_check(repo, head_sha, test_code) -> CheckResult

Both inputs are hostile: the PR's code, and the test (an LLM wrote it after
reading attacker-controlled text). Pipeline:

    D1  fetch_source:   download the tarball at head_sha (size cap) → extract_safely
    D2  stage 1:        install dependencies (network on, binary wheels only)
    D3  stage 2:        run the test (network off, read-only, no capabilities, limits)
    E   parse_junit:    pytest's JUnit XML → CheckResult

Only D1 is implemented so far.
"""

import asyncio
import io
import logging
import re
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from reviewer.ingest.github_client import GitHubClient

logger = logging.getLogger(__name__)

# Both end up in a URL path: validate them, don't trust "it came from the webhook".
_REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_SHA = re.compile(r"^[0-9a-f]{40}$")

# Longer names are refused outright: the 2025 tarfile filter bypasses
# (CVE-2025-4517 and friends) relied on paths longer than PATH_MAX.
MAX_PATH_LENGTH = 1024


@dataclass(frozen=True, slots=True)
class Limits:
    """Resource caps for one run_check. D3 adds the container limits (memory, CPU, pids, timeout)."""

    max_tarball_bytes: int = 50 * 1024 * 1024  # compressed download
    max_unpacked_bytes: int = 200 * 1024 * 1024  # sum of file sizes after extraction (gzip bombs)
    max_files: int = 20_000  # archive entries, checked while reading (no huge member lists)


DEFAULT_LIMITS = Limits()


class Failure(BaseModel):
    """One failing test from the JUnit report (filled in by E)."""

    name: str
    message: str
    trace: str  # truncated


class CheckResult(BaseModel):
    """What run_check returns; travels as JSON over MCP in Phase 3."""

    status: Literal["failed", "passed", "error", "timeout"]
    passed: int
    failed: int
    errors: int
    skipped: int
    failures: list[Failure]
    duration_s: float
    output_tail: str  # last ~2 KB of container output, for debugging "error"


class SandboxError(Exception):
    """run_check could not set up or run the sandbox (not a test result)."""


class UnsafeArchiveError(SandboxError):
    """The tarball is malformed, too big, or tries to write outside the destination."""


async def fetch_source(repo: str, head_sha: str, dest: Path, *, gh: GitHubClient, limits: Limits = DEFAULT_LIMITS) -> Path:
    """Download `repo` at `head_sha` and extract it safely into the empty directory `dest`.

    The download runs on the HOST with the token; the container never sees the
    token. Extraction is CPU work in tarfile, so it runs in a thread to keep the
    event loop free. Raises ValueError for a bad repo/sha, GitHubAPIError
    (incl. ResponseTooLargeError) for the download, UnsafeArchiveError for the archive.
    """
    if not _REPO.match(repo):
        raise ValueError(f"not an owner/name repo: {repo!r}")
    if not _SHA.match(head_sha):
        raise ValueError(f"not a full 40-character commit sha: {head_sha!r}")

    archive = await gh.download_tarball(repo, head_sha, max_bytes=limits.max_tarball_bytes)
    await asyncio.to_thread(extract_safely, archive, dest, limits=limits)
    return dest


def extract_safely(archive: bytes, dest: Path, *, limits: Limits = DEFAULT_LIMITS) -> Path:
    """Extract a GitHub tarball into the empty directory `dest`, stripping its top-level directory.

    GitHub puts everything under one directory (`owner-repo-<sha7>/`); its
    contents land directly in `dest`. All or nothing: every member is checked
    BEFORE anything is written, and if extraction still fails, `dest` is emptied.

    Defence in depth, because the archive is attacker-controlled:
    1. Our own checks, on the names only (no disk access), so they hold on any
       Python version: one top-level directory, no absolute or `..` paths,
       no duplicate names, nothing written THROUGH a symlink, bounded path
       length, and every symlink resolved through the archive's whole symlink
       table must stay inside (catches link chains in any order).
    2. tarfile's "data" filter (also refuses device files and strips setuid bits),
       run twice: on every member up front, then again by extractall itself.
    3. Caps on entry count and unpacked size, checked while reading.
    """
    if not dest.is_dir():
        raise ValueError(f"destination is not a directory: {dest}")
    if any(dest.iterdir()):
        raise ValueError(f"destination is not empty: {dest}")
    dest = dest.resolve()

    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:*") as tar:
            members = _checked_members(tar, dest, limits)
            tar.extractall(dest, members=members, filter="data")
    except tarfile.TarError as err:
        _empty(dest)
        raise UnsafeArchiveError(f"cannot extract the archive: {err}") from err
    except BaseException:
        _empty(dest)
        raise

    logger.info("Extracted %d entries into %s", len(members), dest)
    return dest


def _checked_members(tar: tarfile.TarFile, dest: Path, limits: Limits) -> list[tarfile.TarInfo]:
    """Every member, renamed without the top-level directory, after all checks. Raises UnsafeArchiveError."""
    selected: list[tarfile.TarInfo] = []
    symlinks: dict[str, str] = {}  # link path → its target, both without the prefix
    seen: set[str] = set()
    prefix: str | None = None
    unpacked = 0

    for count, member in enumerate(tar, start=1):  # lazy: stops reading at the first problem
        if count > limits.max_files:
            raise UnsafeArchiveError(f"more than {limits.max_files} entries")
        if len(member.name) > MAX_PATH_LENGTH or len(member.linkname) > MAX_PATH_LENGTH:
            raise UnsafeArchiveError(f"path longer than {MAX_PATH_LENGTH} characters")

        top, _, rest = member.name.partition("/")
        if prefix is None:
            prefix = top
        if top != prefix or top in ("", ".", ".."):
            raise UnsafeArchiveError(f"{member.name!r} is outside the archive's single top-level directory")
        rest = rest.rstrip("/")
        if not rest:
            if not member.isdir():
                raise UnsafeArchiveError(f"top-level entry {member.name!r} is not a directory")
            continue  # the top-level directory itself is not extracted

        _check_path(rest, member.name)

        # A second entry with the same name would overwrite the first, and if
        # the first is a symlink, the write FOLLOWS it. Git never needs duplicates.
        if rest in seen:
            raise UnsafeArchiveError(f"{member.name!r} appears twice in the archive")
        seen.add(rest)

        # Writing INTO a path that an earlier member declared as a symlink is how
        # link-chain escapes work. Real repos don't need it, so refuse it.
        parts = rest.split("/")
        for i in range(1, len(parts)):
            if "/".join(parts[:i]) in symlinks:
                raise UnsafeArchiveError(f"{member.name!r} is written through the symlink {'/'.join(parts[:i])!r}")

        if member.issym():
            if member.linkname.startswith("/"):
                raise UnsafeArchiveError(f"symlink {member.name!r} is absolute: {member.linkname!r}")
            symlinks[rest] = member.linkname  # resolved against ALL links once every member is read
        elif member.islnk():
            # A hard link's target is an archive path, so it carries the prefix too.
            link_top, _, link_rest = member.linkname.partition("/")
            if link_top != prefix or not link_rest:
                raise UnsafeArchiveError(f"hard link {member.name!r} points outside: {member.linkname!r}")
            _check_path(link_rest, member.linkname)
            member.linkname = link_rest

        member.name = rest
        try:
            safe = tarfile.data_filter(member, str(dest))
        except tarfile.FilterError as err:
            raise UnsafeArchiveError(f"{member.name!r}: {err}") from err

        if safe.isfile():
            unpacked += safe.size
            if unpacked > limits.max_unpacked_bytes:
                raise UnsafeArchiveError(f"unpacks to more than {limits.max_unpacked_bytes} bytes")
        selected.append(safe)

    if prefix is None:
        raise UnsafeArchiveError("the archive is empty")

    # Only now is the whole symlink table known: "q -> a/b/.." looks harmless on
    # its own, but escapes if "a/b -> .." (which may come later in the archive).
    for link in symlinks:
        if not _resolves_inside(link, symlinks):
            raise UnsafeArchiveError(f"symlink {link!r} resolves outside the destination")
    return selected


MAX_SYMLINK_HOPS = 40  # like the kernel's limit: deeper chains are treated as a loop


def _resolves_inside(link: str, symlinks: dict[str, str]) -> bool:
    """Resolve `link` virtually (no disk access) through the archive's own symlinks; False if it leaves the root.

    Walks the path one component at a time like the kernel does: `..` pops a
    component (popping past the root = escape), and a component that is itself
    a symlink is replaced by that link's target, relative to the link's directory.
    """
    current: list[str] = link.split("/")[:-1]  # the link's directory
    pending: list[str] = symlinks[link].split("/")
    hops = 1
    while pending:
        part = pending.pop(0)
        if part in ("", "."):
            continue
        if part == "..":
            if not current:
                return False
            current.pop()
            continue
        current.append(part)
        path = "/".join(current)
        if path in symlinks:
            hops += 1
            if hops > MAX_SYMLINK_HOPS:
                return False
            target = symlinks[path]
            if target.startswith("/"):
                return False
            current.pop()  # the target is relative to the link's directory
            pending = target.split("/") + pending
    return True


def _check_path(path: str, original: str) -> None:
    """Refuse absolute paths and any `..` component (checked on the text, before touching the disk)."""
    if path.startswith("/") or "\\" in path or "\x00" in path:
        raise UnsafeArchiveError(f"unsafe path {original!r}")
    if ".." in path.split("/"):
        raise UnsafeArchiveError(f"path {original!r} contains '..'")


def _empty(dest: Path) -> None:
    """Delete everything inside `dest` (not `dest` itself) after a failed extraction."""
    for child in dest.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


async def run_check(
    repo: str, head_sha: str, test_code: str, *, gh: GitHubClient, limits: Limits = DEFAULT_LIMITS
) -> CheckResult:
    """D2-D3 (next): fetch_source → install → run the test in the sandbox → parse_junit."""
    raise NotImplementedError("run_check needs D2 (install) and D3 (locked-down test run)")
