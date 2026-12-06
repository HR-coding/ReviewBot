"""WorkspaceCache: one preparation per commit, failures remembered only when permanent, safe eviction.

`prepare` is a fake that writes a few files and can be held at a gate, so the
tests control exactly when a preparation finishes. No Docker, no GitHub.
"""

import asyncio
from collections.abc import Callable
from pathlib import Path

import pytest

from reviewer.github import GitHubAPIError, ResponseTooLargeError
from reviewer.mcp_server.workspaces import WorkspaceCache, WorkspaceUnavailableError
from reviewer.sandbox.data_models import SandboxError
from reviewer.sandbox.download_source import UnsafeArchiveError
from reviewer.sandbox.install_dependencies import DependenciesTooLargeError, UnsafeRequirementsError
from reviewer.sandbox.run_check import Workspace

REPO = "owner/name"
SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40


class FakePrepare:
    """Stands in for prepare_workspace. Each call writes src/ and deps/, waits at the gate, then
    raises the next scripted failure (None = succeed)."""

    def __init__(self, failures: list[BaseException | None] | None = None, *, gated: bool = False) -> None:
        self.calls: list[tuple[str, str, Path]] = []
        self.failures = list(failures or [])
        self.gate = asyncio.Event()
        if not gated:
            self.gate.set()

    async def __call__(self, repo: str, sha: str, root: Path) -> Workspace:
        self.calls.append((repo, sha, root))
        (root / "src").mkdir()
        (root / "deps").mkdir()
        (root / "src" / "stats.py").write_text("def mean(xs): ...\n")
        await self.gate.wait()
        if self.failures and (failure := self.failures.pop(0)) is not None:
            raise failure
        return Workspace(repo, sha, root / "src", root / "deps")

    def root_of(self, sha: str) -> Path:
        """The directory the first preparation of `sha` was given."""
        return next(root for _, called_sha, root in self.calls if called_sha == sha)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


async def eventually(condition: Callable[[], bool]) -> None:
    """Wait until `condition()` holds; fail after a second (removal runs in a thread)."""
    async with asyncio.timeout(1):
        while not condition():
            await asyncio.sleep(0.005)


async def let_tasks_run() -> None:
    """Give every ready task a few turns of the event loop."""
    for _ in range(10):
        await asyncio.sleep(0)


async def use(cache: WorkspaceCache, sha: str) -> Workspace:
    async with cache.lease(REPO, sha) as workspace:
        return workspace


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path / "workspaces"


def leftovers(root: Path) -> list[Path]:
    return sorted(root.iterdir())


@pytest.mark.anyio
class TestSingleFlight:
    async def test_concurrent_callers_share_one_preparation(self, root):
        prepare = FakePrepare(gated=True)
        cache = WorkspaceCache(root, prepare)

        tasks = [asyncio.create_task(use(cache, SHA_A)) for _ in range(3)]
        await eventually(lambda: len(prepare.calls) == 1)
        await let_tasks_run()
        assert len(prepare.calls) == 1  # the other two are waiting, not preparing

        prepare.gate.set()
        first, second, third = await asyncio.gather(*tasks)
        assert first is second is third
        assert len(prepare.calls) == 1
        assert (first.src / "stats.py").is_file()

    async def test_different_commits_are_prepared_in_parallel(self, root):
        prepare = FakePrepare(gated=True)
        cache = WorkspaceCache(root, prepare)

        tasks = [asyncio.create_task(use(cache, sha)) for sha in (SHA_A, SHA_B)]
        await eventually(lambda: len(prepare.calls) == 2)
        assert sorted(sha for _, sha, _ in prepare.calls) == [SHA_A, SHA_B]  # both started; the lock is per commit

        prepare.gate.set()
        await asyncio.gather(*tasks)

    async def test_leases_on_a_ready_workspace_overlap(self, root):
        # If the lock were held for the whole lease, the inner lease would wait
        # forever for the outer one to end.
        cache = WorkspaceCache(root, FakePrepare())
        async with cache.lease(REPO, SHA_A) as outer:
            async with asyncio.timeout(1):
                async with cache.lease(REPO, SHA_A) as inner:
                    assert inner is outer


@pytest.mark.anyio
class TestFailures:
    @pytest.mark.parametrize(
        "error",
        [
            UnsafeArchiveError("entry escapes the destination: ../x"),
            UnsafeRequirementsError("line 1: pip options are not allowed: '--index-url http://evil'"),
            ResponseTooLargeError("tarball is 60000000 bytes, over the 52428800-byte cap"),
            DependenciesTooLargeError("dependencies take 2000000000 bytes, over the 1073741824-byte cap"),
        ],
    )
    async def test_failure_caused_by_the_commit_is_remembered(self, root, error):
        prepare = FakePrepare([error])
        cache = WorkspaceCache(root, prepare)

        for _ in range(2):
            with pytest.raises(WorkspaceUnavailableError, match="can't be checked") as info:
                await use(cache, SHA_A)
            assert str(error.args[0]) in str(info.value)

        assert len(prepare.calls) == 1  # the second call didn't try again
        assert leftovers(root) == []  # the half-prepared directory was deleted

    @pytest.mark.parametrize(
        "error",
        [
            SandboxError("cannot connect to the docker daemon"),
            SandboxError("pip install failed (exit 1)"),
            GitHubAPIError("Service Unavailable", 503),
        ],
    )
    async def test_other_failures_are_retried_next_time(self, root, error):
        prepare = FakePrepare([error, None])
        cache = WorkspaceCache(root, prepare)

        with pytest.raises(type(error)) as info:
            await use(cache, SHA_A)
        assert not isinstance(info.value, WorkspaceUnavailableError)
        assert leftovers(root) == []

        workspace = await use(cache, SHA_A)
        assert len(prepare.calls) == 2
        assert leftovers(root) == [workspace.src.parent]

    async def test_cancelled_preparation_leaves_nothing_behind(self, root):
        prepare = FakePrepare(gated=True)
        cache = WorkspaceCache(root, prepare)

        first = asyncio.create_task(use(cache, SHA_A))
        second = asyncio.create_task(use(cache, SHA_A))
        await eventually(lambda: len(prepare.calls) == 1)
        first.cancel()  # e.g. the review hit its time cap

        # The waiting caller takes over and prepares from scratch.
        await eventually(lambda: len(prepare.calls) == 2)
        abandoned = prepare.calls[0][2]
        await eventually(lambda: not abandoned.exists())

        prepare.gate.set()
        workspace = await second
        assert workspace.src.parent == prepare.calls[1][2]
        with pytest.raises(asyncio.CancelledError):
            await first


@pytest.mark.anyio
class TestEviction:
    async def test_least_recently_used_goes_first(self, root):
        clock = FakeClock()
        prepare = FakePrepare()
        cache = WorkspaceCache(root, prepare, max_entries=2, clock=clock)

        for now, sha in [(0, SHA_A), (1, SHA_B), (2, SHA_A), (3, SHA_C)]:
            clock.now = now
            await use(cache, sha)

        assert not prepare.root_of(SHA_B).exists()  # B was used less recently than A
        assert prepare.root_of(SHA_A).exists()
        assert prepare.root_of(SHA_C).exists()
        assert [sha for _, sha, _ in prepare.calls] == [SHA_A, SHA_B, SHA_C]

    async def test_workspace_in_use_is_never_evicted(self, root):
        prepare = FakePrepare()
        cache = WorkspaceCache(root, prepare, max_entries=1)

        async with cache.lease(REPO, SHA_A):
            await use(cache, SHA_B)  # over the limit, but A is being read by a test
            assert prepare.root_of(SHA_A).exists()

        await use(cache, SHA_B)  # A is idle now, and the oldest
        assert not prepare.root_of(SHA_A).exists()
        assert len(prepare.calls) == 2  # B was reused, not prepared again

    async def test_idle_workspace_expires(self, root):
        clock = FakeClock()
        prepare = FakePrepare()
        cache = WorkspaceCache(root, prepare, ttl=10, clock=clock)

        await use(cache, SHA_A)
        clock.now = 5
        await use(cache, SHA_B)
        assert prepare.root_of(SHA_A).exists()  # idle for 5 s: not expired yet

        clock.now = 16
        await use(cache, SHA_B)
        assert not prepare.root_of(SHA_A).exists()  # idle for 16 s
        assert prepare.root_of(SHA_B).exists()  # idle for 11 s too, but it's the one being leased
        assert len(prepare.calls) == 2  # so it was reused, not prepared again

    async def test_remembered_failure_expires_too(self, root):
        clock = FakeClock()
        prepare = FakePrepare([UnsafeArchiveError("bad entry"), None])
        cache = WorkspaceCache(root, prepare, ttl=10, clock=clock)

        with pytest.raises(WorkspaceUnavailableError):
            await use(cache, SHA_A)
        clock.now = 11
        await use(cache, SHA_A)
        assert len(prepare.calls) == 2

    def test_max_entries_below_one_is_rejected(self, root):
        with pytest.raises(ValueError, match="max_entries"):
            WorkspaceCache(root, FakePrepare(), max_entries=0)


@pytest.mark.anyio
class TestClose:
    async def test_close_deletes_everything_and_refuses_new_leases(self, root):
        cache = WorkspaceCache(root, FakePrepare())
        await use(cache, SHA_A)
        await use(cache, SHA_B)

        await cache.close()
        assert leftovers(root) == []
        with pytest.raises(WorkspaceUnavailableError, match="closed"):
            await use(cache, SHA_A)

    async def test_preparation_finishing_after_close_cleans_up(self, root):
        prepare = FakePrepare(gated=True)
        cache = WorkspaceCache(root, prepare)

        task = asyncio.create_task(use(cache, SHA_A))
        await eventually(lambda: len(prepare.calls) == 1)
        await cache.close()
        prepare.gate.set()

        with pytest.raises(WorkspaceUnavailableError, match="closed"):
            await task
        assert leftovers(root) == []
