"""Workspaces shared by every check on one commit: prepared once, reused, then deleted.

Preparing a workspace (download, extract, pip install) takes seconds to
minutes, and one review may run several checks on the same commit, some at the
same moment. The cache makes sure that:

- each (repo, sha) is prepared at most once at a time, and callers that arrive
  during the preparation wait for it and share the result (single-flight);
- a failure the commit itself causes is remembered, so it isn't repeated on
  every call; any other failure is not, so the next call tries again;
- workspaces are deleted when idle too long or when there are too many, but
  never while a lease on them is held (a test may be reading them).
"""

import asyncio
import logging
import tempfile
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from reviewer.github import ResponseTooLargeError
from reviewer.sandbox.data_models import SandboxError
from reviewer.sandbox.docker_helpers import remove_tree
from reviewer.sandbox.download_source import UnsafeArchiveError
from reviewer.sandbox.install_dependencies import DependenciesTooLargeError, UnsafeRequirementsError
from reviewer.sandbox.run_check import Workspace

logger = logging.getLogger(__name__)

# prepare(repo, sha, empty_directory) -> Workspace. In production this is
# prepare_workspace with the GitHub client bound; tests pass a fake.
PrepareFn = Callable[[str, str, Path], Awaitable[Workspace]]

# Failures caused by the commit itself: preparing it again gives the same result.
# Anything else (Docker down, a GitHub 5xx, a pip or network failure, a
# cancellation) may succeed next time, so it is not remembered.
PERMANENT_ERRORS = (UnsafeArchiveError, UnsafeRequirementsError, ResponseTooLargeError, DependenciesTooLargeError)


class WorkspaceUnavailableError(SandboxError):
    """This commit can't be prepared, for a reason that won't change (or the cache is closed)."""


@dataclass
class _Entry:
    """The cache's record for one (repo, sha)."""

    last_used: float
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)  # held only while preparing
    root: Path | None = None  # the directory holding src/ and deps/
    workspace: Workspace | None = None  # set once preparation succeeded
    error: str | None = None  # set once preparation failed permanently
    users: int = 0  # leases held right now; an entry in use is never evicted


class WorkspaceCache:
    """Prepared workspaces keyed by (repo, sha). Use `async with cache.lease(repo, sha) as ws:`."""

    def __init__(
        self,
        root: Path,
        prepare: PrepareFn,
        *,
        max_entries: int = 4,
        ttl: float = 1800.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        root.mkdir(mode=0o700, exist_ok=True)
        self._root = root
        self._prepare = prepare
        self._max_entries = max_entries
        self._ttl = ttl
        self._clock = clock
        self._entries: dict[tuple[str, str], _Entry] = {}
        self._closed = False

    @asynccontextmanager
    async def lease(self, repo: str, sha: str) -> AsyncGenerator[Workspace, None]:
        """The workspace for `repo` at `sha`, prepared now or earlier; it stays on disk until the lease ends.

        Raises WorkspaceUnavailableError for a commit that can't be prepared
        (also on every later call), and whatever `prepare` raised for any other failure.
        """
        if self._closed:
            raise WorkspaceUnavailableError("the workspace cache is closed")

        key = (repo, sha)
        # Evict first: once we hold an entry it counts as in use, so an expired
        # entry for this very commit (or an expired remembered failure) would never go.
        await self._evict(incoming=key)

        # No await between the lookup and `users += 1`: no other task can run in
        # between, so an eviction can't remove the entry we just found.
        entry = self._entries.get(key)
        if entry is None:
            entry = _Entry(last_used=self._clock())
            self._entries[key] = entry
        entry.users += 1
        try:
            workspace = await self._ready(entry, repo, sha)
            yield workspace  # outside the lock: checks on the same commit run in parallel
        finally:
            entry.users -= 1
            entry.last_used = self._clock()

    async def close(self) -> None:
        """Delete every prepared workspace; later leases raise. Call it at shutdown."""
        self._closed = True
        entries = list(self._entries.values())
        self._entries.clear()
        for entry in entries:
            # One still being prepared deletes its own directory when it finishes.
            if entry.workspace is not None and entry.root is not None:
                await self._remove(entry.root)

    async def _ready(self, entry: _Entry, repo: str, sha: str) -> Workspace:
        async with entry.lock:
            # Whoever held the lock before us may have finished the job.
            if entry.workspace is not None:
                return entry.workspace
            if entry.error is not None:
                raise WorkspaceUnavailableError(entry.error)

            root = Path(await asyncio.to_thread(tempfile.mkdtemp, prefix="ws-", dir=self._root))  # 0700
            try:
                workspace = await self._prepare(repo, sha, root)
            except PERMANENT_ERRORS as err:
                await self._remove(root)
                entry.error = f"{repo}@{sha[:7]} can't be checked: {err}"
                logger.warning("%s", entry.error)
                raise WorkspaceUnavailableError(entry.error) from err
            except BaseException:
                # Transient, or cancelled: leave nothing on disk and nothing
                # cached, so the next caller (maybe one waiting on the lock) starts over.
                await self._remove(root)
                raise

            if self._closed:  # shut down while we were preparing
                await self._remove(root)
                raise WorkspaceUnavailableError("the workspace cache is closed")
            entry.root = root
            entry.workspace = workspace
            logger.info("Prepared workspace for %s@%s in %s", repo, sha[:7], root)
            return workspace

    async def _evict(self, *, incoming: tuple[str, str]) -> None:
        """Remove idle entries that expired, then the least recently used idle ones over the limit.

        `incoming` is the commit about to be leased. Its workspace is kept (it is
        about to be used, and a commit's files never change); a remembered
        failure for it is dropped once expired, so the commit gets tried again.
        If it is new, room is made for it.
        """
        now = self._clock()
        idle = {key: entry for key, entry in self._entries.items() if entry.users == 0}
        incoming_entry = idle.pop(incoming, None)

        doomed = {key for key, entry in idle.items() if now - entry.last_used > self._ttl}
        if incoming_entry is not None and incoming_entry.error is not None and now - incoming_entry.last_used > self._ttl:
            doomed.add(incoming)

        after_lease = len(self._entries) + (incoming not in self._entries or incoming in doomed)
        excess = after_lease - len(doomed) - self._max_entries
        if excess > 0:
            # When every other entry is in use, the cache stays over the limit for
            # a while rather than delete a workspace a test is reading.
            by_age = sorted((key for key in idle if key not in doomed), key=lambda key: idle[key].last_used)
            doomed.update(by_age[:excess])

        # Out of the dict first, then off the disk: a lease that starts during the
        # removal finds no entry and prepares a fresh one, never a half-deleted one.
        removed = [(key, self._entries.pop(key)) for key in doomed]
        for (repo, sha), entry in removed:
            if entry.root is not None:
                logger.info("Evicting workspace for %s@%s", repo, sha[:7])
                await self._remove(entry.root)

    async def _remove(self, path: Path) -> None:
        # Never raises: a failed delete must not hide the error that led here.
        # Whatever is left is removed with the server's directory at shutdown,
        # or by the next server's startup sweep.
        try:
            await asyncio.to_thread(remove_tree, path)
        except Exception as err:
            logger.error("Could not delete workspace %s: %s", path, err)
