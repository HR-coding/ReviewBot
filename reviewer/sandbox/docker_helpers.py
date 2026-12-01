"""Docker helpers shared by the install and test containers, plus cleanup."""

import contextlib
import logging
import shutil
import stat
from datetime import datetime, timezone
from pathlib import Path

import docker
from docker.errors import DockerException
from docker.models.containers import Container
from docker.types import Mount

logger = logging.getLogger(__name__)

SANDBOX_IMAGE = "pr-reviewer-runner:py3.12"  # built from reviewer/sandbox/Dockerfile
SANDBOX_USER = "10001:10001"

# Every sandbox container carries this label, so leftovers can be found and removed.
SANDBOX_LABELS = {"pr-reviewer": "sandbox"}

# A labelled container this old is a leftover: none of ours runs for more than a few minutes.
STALE_CONTAINER_AGE_S = 3600

# Prefix for a container command: sets umask 000, then execs the rest.
# "$@" passes the arguments after "sh" to exec unchanged; the shell parses none of them.
# Files that uid 10001 writes into a bind mount are then deletable by the host user.
UMASK_000 = ["sh", "-c", 'umask 000 && exec "$@"', "sh"]


def require_local_image(client: docker.DockerClient, image: str) -> None:
    """Raise ImageNotFound unless `image` is already built on this machine.

    containers.run() pulls a missing image from a registry and retries. The
    sandbox must only ever run the image built from reviewer/sandbox/Dockerfile.
    """
    client.images.get(image)


def log_tail(container: Container, max_bytes: int = 2048) -> str:
    """The last `max_bytes` of the container's output, or a note if it can't be read."""
    try:
        logs: bytes = container.logs(stdout=True, stderr=True, tail=200)
    except DockerException:
        return "(logs unavailable)"
    return logs[-max_bytes:].decode("utf-8", errors="replace")


def remove_tree(path: Path, *, image: str = SANDBOX_IMAGE) -> None:
    """Delete `path`, including anything uid 10001 wrote into it.

    umask 000 makes almost everything deletable by the host user, but code in a
    container can still `chmod 000` a directory it created, and the host user
    can't open a directory owned by 10001 to delete its contents. If a plain
    rmtree fails, a short container running as 10001 (the owner) opens up the
    permissions first.

    That container mounts only the world-writable (0777) directories directly
    inside `path`, which are the ones handed to 10001 (out/, deps/). `path`
    itself is 0700 and owned by the host user, so 10001 couldn't enter it.
    """
    if not path.exists():
        return
    try:
        shutil.rmtree(path)
        return
    except PermissionError:
        logger.info("Unlocking %s with a uid 10001 container before deleting it", path)

    shared = [
        child
        for child in path.iterdir()
        if child.is_dir() and not child.is_symlink() and child.stat().st_mode & stat.S_IWOTH
    ]
    try:
        client = docker.from_env()
        try:
            client.containers.run(
                image,
                ["sh", "-c", "chmod -R a+rwx /x 2>/dev/null; exit 0"],
                remove=True,
                labels=SANDBOX_LABELS,
                network_mode="none",
                read_only=True,
                cap_drop=["ALL"],
                security_opt=["no-new-privileges"],
                user=SANDBOX_USER,
                mem_limit="64m",
                pids_limit=16,
                mounts=[
                    Mount(target=f"/x/{i}", source=str(child.resolve()), type="bind", read_only=False)
                    for i, child in enumerate(shared)
                ],
            )
        finally:
            client.close()
    except DockerException as err:
        logger.error("Could not unlock %s: %s", path, err)
    shutil.rmtree(path, ignore_errors=True)
    if path.exists():
        logger.error("Could not delete %s; remove it by hand", path)


def remove_stale_containers(*, max_age_s: float = STALE_CONTAINER_AGE_S) -> int:
    """Remove sandbox containers older than `max_age_s`, left behind by a crash. Returns how many.

    Call it at startup. Only old containers are removed: another server on this
    machine may be running a test right now, and every container we start is
    killed long before it reaches this age (install 300 s, test 120 s).
    """
    try:
        client = docker.from_env()
    except DockerException as err:
        logger.warning("Cannot check for stale sandbox containers: %s", err)
        return 0
    removed = 0
    now = datetime.now(timezone.utc)
    try:
        label = ",".join(f"{k}={v}" for k, v in SANDBOX_LABELS.items())
        for container in client.containers.list(all=True, filters={"label": label}):
            created = datetime.fromisoformat(container.attrs["Created"])
            if (now - created).total_seconds() < max_age_s:
                continue
            with contextlib.suppress(DockerException):
                container.remove(force=True)
                removed += 1
    finally:
        client.close()
    if removed:
        logger.warning("Removed %d stale sandbox containers", removed)
    return removed
