"""Per-server working directories (reviewer/sandbox/work_dir.py).

Locks are per open file, so one process can play both a running server (holds
the lock) and another server sweeping (tries to take it).
"""

import os
from pathlib import Path

import pytest

from reviewer.sandbox.data_models import SandboxError
from reviewer.sandbox.work_dir import LOCK_FILE, WorkDir, remove_abandoned_work_dirs


@pytest.fixture
def base(tmp_path) -> Path:
    return tmp_path / "base"


def abandoned(base: Path, name: str = "server-dead", *, with_lock: bool = True) -> Path:
    """A directory left by a server that died: files inside, lock file present but not held."""
    path = base / name
    (path / "run-check-1" / "out").mkdir(parents=True)
    (path / "run-check-1" / "out" / "junit.xml").write_text("<testsuites/>")
    if with_lock:
        (path / LOCK_FILE).touch()
    return path


class TestWorkDir:
    def test_create_and_close(self, base):
        work = WorkDir.create(base)
        assert work.path.parent == base and work.path.name.startswith("server-")
        assert (base.stat().st_mode & 0o777) == 0o700
        assert (work.path.stat().st_mode & 0o777) == 0o700
        (work.path / "run-check-1" / "out").mkdir(parents=True)
        work.close()
        assert not work.path.exists()

    def test_two_servers_get_separate_directories(self, base):
        first, second = WorkDir.create(base), WorkDir.create(base)
        try:
            assert first.path != second.path
        finally:
            first.close()
            second.close()

    @pytest.mark.parametrize("mode", [0o755, 0o750, 0o701])
    def test_base_readable_by_others_is_refused(self, base, mode):
        base.mkdir()
        base.chmod(mode)
        with pytest.raises(SandboxError, match="0700"):
            WorkDir.create(base)

    def test_base_that_is_a_symlink_is_refused(self, tmp_path, base):
        target = tmp_path / "elsewhere"
        target.mkdir(mode=0o700)
        base.symlink_to(target)
        with pytest.raises(SandboxError):
            WorkDir.create(base)
        assert list(target.iterdir()) == []


class TestRemoveAbandonedWorkDirs:
    def test_missing_base(self, base):
        assert remove_abandoned_work_dirs(base) == 0
        assert not base.exists()

    def test_removes_dead_servers_directories(self, base):
        base.mkdir(mode=0o700)
        dead = abandoned(base)
        no_lock = abandoned(base, "server-nolock", with_lock=False)
        assert remove_abandoned_work_dirs(base) == 2
        assert not dead.exists() and not no_lock.exists()

    def test_keeps_a_running_servers_directory(self, base):
        running = WorkDir.create(base)
        try:
            (running.path / "run-check-1").mkdir()
            assert remove_abandoned_work_dirs(base) == 0
            assert (running.path / "run-check-1").is_dir()
        finally:
            running.close()

    def test_ignores_other_entries(self, tmp_path, base):
        base.mkdir(mode=0o700)
        (base / "notes.txt").write_text("keep")
        (base / "other-dir").mkdir()
        outside = tmp_path / "outside"
        (outside / "important").mkdir(parents=True)
        (base / "server-link").symlink_to(outside)  # must not be followed
        assert remove_abandoned_work_dirs(base) == 0
        assert (base / "notes.txt").exists() and (base / "other-dir").exists()
        assert (outside / "important").is_dir()

    def test_files_dirs_and_symlinks_inside_are_removed_without_following(self, tmp_path, base):
        base.mkdir(mode=0o700)
        dead = abandoned(base)
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "keep").write_text("x")
        (dead / "link").symlink_to(outside)
        (dead / "file").write_text("x")
        assert remove_abandoned_work_dirs(base) == 1
        assert (outside / "keep").exists()

    def test_lock_is_released_when_the_owner_closes_its_file(self, base):
        work = WorkDir.create(base)
        # Simulate the process dying: the kernel closes its files, releasing the lock.
        os.close(work._lock_fd)  # noqa: SLF001
        assert remove_abandoned_work_dirs(base) == 1
        assert not work.path.exists()
