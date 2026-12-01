"""A private working directory for each server process, and cleanup of the ones dead processes left.

Several servers can run on one machine at once (the webhook app and the MCP
Inspector, say), so a server must never delete another one's files. Each server
creates its own directory under <tmp>/pr-reviewer-<uid>/ and holds an exclusive
lock on a file inside it while it runs. The kernel drops that lock when the
process exits, however it exits (crash, kill -9), so a directory whose lock can
be taken belongs to a dead process and is safe to delete.

    <tmp>/pr-reviewer-1000/          0700, ours; checked before use
        .sweep.lock                  held briefly while creating or sweeping
        server-k2j4x1/               one per running server
            .lock                    held for the server's whole life
            run-check-.../           its sandbox files
"""

import fcntl
import logging
import os
import stat
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from reviewer.sandbox.data_models import SandboxError
from reviewer.sandbox.docker_helpers import SANDBOX_IMAGE, remove_tree

logger = logging.getLogger(__name__)

SERVER_PREFIX = "server-"
LOCK_FILE = ".lock"
SWEEP_LOCK_FILE = ".sweep.lock"


def default_base() -> Path:
    """<tmp>/pr-reviewer-<uid>: one base per user, so users on a shared machine never collide."""
    return Path(tempfile.gettempdir()) / f"pr-reviewer-{os.getuid()}"


class WorkDir:
    """This server's own directory, locked for as long as the server runs. Use create() and close()."""

    def __init__(self, path: Path, lock_fd: int) -> None:
        self.path = path
        self._lock_fd = lock_fd

    @classmethod
    def create(cls, base: Path) -> "WorkDir":
        """Create and lock a new server directory under `base`. Blocking: call it in a thread."""
        _prepare_base(base)
        # Hold the sweep lock while the directory exists but isn't locked yet:
        # otherwise another server's sweep could take its free lock and delete it.
        with _sweep_lock(base):
            path = Path(tempfile.mkdtemp(prefix=SERVER_PREFIX, dir=base))  # 0700
            fd = os.open(path / LOCK_FILE, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # can't fail: nobody else knows the path yet
        logger.info("Working directory: %s", path)
        return cls(path, fd)

    def close(self, *, image: str = SANDBOX_IMAGE) -> None:
        """Delete everything in the directory, then the directory. Blocking: call it in a thread."""
        _remove_contents(self.path, image=image)
        os.close(self._lock_fd)
        (self.path / LOCK_FILE).unlink(missing_ok=True)
        try:
            self.path.rmdir()
        except OSError as err:
            logger.error("Could not delete %s: %s", self.path, err)


def remove_abandoned_work_dirs(base: Path, *, image: str = SANDBOX_IMAGE) -> int:
    """Delete server directories whose server is no longer running. Returns how many.

    Blocking: call it in a thread. Directories of running servers are left alone.
    """
    if not base.exists():
        return 0
    _prepare_base(base)
    removed = 0
    with _sweep_lock(base):
        for path in base.iterdir():
            if not path.name.startswith(SERVER_PREFIX) or path.is_symlink() or not path.is_dir():
                continue
            try:
                fd = os.open(path / LOCK_FILE, os.O_RDWR | os.O_NOFOLLOW)
            except FileNotFoundError:
                fd = None  # died before creating its lock; the sweep lock makes this unlikely
            try:
                if fd is not None:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue  # a running server holds it
                _remove_contents(path, image=image)
                (path / LOCK_FILE).unlink(missing_ok=True)
                path.rmdir()
                removed += 1
            except OSError as err:
                logger.error("Could not delete abandoned %s: %s", path, err)
            finally:
                if fd is not None:
                    os.close(fd)
    if removed:
        logger.warning("Removed %d working directories left by servers that exited", removed)
    return removed


def _prepare_base(base: Path) -> None:
    """Create `base` if needed, and refuse to use it unless it's a 0700 directory we own.

    The system temp directory is shared by every user. Someone else could create
    <tmp>/pr-reviewer-<our uid> first, as a directory they can read or as a
    symlink to somewhere we'd then delete files in.
    """
    base.mkdir(mode=0o700, exist_ok=True)
    info = base.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise SandboxError(f"{base} must be a directory owned by uid {os.getuid()} with mode 0700")


@contextmanager
def _sweep_lock(base: Path) -> Generator[None, None, None]:
    """Exclusive lock on <base>/.sweep.lock; waits until it's free."""
    fd = os.open(base / SWEEP_LOCK_FILE, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # closing releases the lock


def _remove_contents(path: Path, *, image: str) -> None:
    # remove_tree unlocks only the 0777 directories directly inside the path it
    # is given, so it's called on each entry here, not on the server directory.
    for child in path.iterdir():
        if child.name == LOCK_FILE:
            continue
        if child.is_dir() and not child.is_symlink():
            remove_tree(child, image=image)
        else:
            child.unlink(missing_ok=True)
