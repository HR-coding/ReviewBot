"""Download a PR's source at one commit and extract it safely.

The tarball comes from GitHub but its content is chosen by the PR author, and
extraction runs on the host, next to our secrets. Every entry is checked
before anything is written.
"""

import asyncio
import io
import logging
import re
import shutil
import tarfile
from pathlib import Path

from reviewer.ingest.github_client import GitHubClient
from reviewer.sandbox.data_models import DEFAULT_LIMITS, Limits, SandboxError

logger = logging.getLogger(__name__)

# Both end up in a URL path, so they are validated even though they come from the webhook.
_REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_SHA = re.compile(r"^[0-9a-f]{40}$")

# Longer names are refused outright: the 2025 tarfile filter bypasses
# (CVE-2025-4517 and related) relied on paths longer than PATH_MAX.
MAX_PATH_LENGTH = 1024

MAX_SYMLINK_HOPS = 40  # like the kernel's limit: deeper chains are treated as a loop


class UnsafeArchiveError(SandboxError):
    """The tarball is malformed, too big, or tries to write outside the destination."""


async def fetch_source(repo: str, head_sha: str, dest: Path, *, gh: GitHubClient, limits: Limits = DEFAULT_LIMITS) -> Path:
    """Download `repo` at `head_sha` and extract it into the empty directory `dest`.

    The download runs on the host with the token; containers never see the
    token. Extraction is CPU work, so it runs in a thread to keep the event loop free.

    Raises ValueError for a bad repo or sha, GitHubAPIError (including
    ResponseTooLargeError) for the download, and UnsafeArchiveError for the archive.
    """
    if not _REPO.match(repo):
        raise ValueError(f"not an owner/name repo: {repo!r}")
    if not _SHA.match(head_sha):
        raise ValueError(f"not a full 40-character commit sha: {head_sha!r}")

    archive = await gh.download_tarball(repo, head_sha, max_bytes=limits.max_tarball_bytes)
    await asyncio.to_thread(extract_safely, archive, dest, limits=limits)
    return dest


def extract_safely(archive: bytes, dest: Path, *, limits: Limits = DEFAULT_LIMITS) -> Path:
    """Extract a GitHub tarball into the empty directory `dest`, without its top-level directory.

    GitHub puts everything under one directory (`owner-repo-<sha7>/`); its
    contents land directly in `dest`. All or nothing: every entry is checked
    before anything is written, and if extraction still fails, `dest` is emptied.

    Three layers, because the archive is attacker-controlled:
    1. Our own checks on the names only, so they hold on any Python version:
       one top-level directory, no absolute or `..` paths, no duplicate names,
       nothing written through a symlink, bounded path length, and every
       symlink, resolved through the archive's whole symlink table, stays inside.
    2. tarfile's "data" filter (also refuses device files and strips setuid bits),
       run on every entry up front and again by extractall itself.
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
    """Every entry, renamed without the top-level directory, after all checks. Raises UnsafeArchiveError."""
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
        # the first is a symlink, the write follows it. Git never needs duplicates.
        if rest in seen:
            raise UnsafeArchiveError(f"{member.name!r} appears twice in the archive")
        seen.add(rest)

        # Writing into a path that an earlier entry declared as a symlink is how
        # link-chain escapes work. Real repos don't need it, so it is refused.
        parts = rest.split("/")
        for i in range(1, len(parts)):
            if "/".join(parts[:i]) in symlinks:
                raise UnsafeArchiveError(f"{member.name!r} is written through the symlink {'/'.join(parts[:i])!r}")

        if member.issym():
            if member.linkname.startswith("/"):
                raise UnsafeArchiveError(f"symlink {member.name!r} is absolute: {member.linkname!r}")
            symlinks[rest] = member.linkname  # resolved against all links once every entry is read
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


def _resolves_inside(link: str, symlinks: dict[str, str]) -> bool:
    """Resolve `link` through the archive's own symlinks, without touching the disk; False if it leaves the root.

    Walks the path one component at a time like the kernel does: `..` pops a
    component (popping past the root is an escape), and a component that is
    itself a symlink is replaced by that link's target, relative to the link's directory.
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
