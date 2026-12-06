"""Install a PR's Python dependencies into a directory, in a container with network access.

The network is on here, so nothing from the PR or from any package may run:
- `--only-binary=:all:`: wheels are only unpacked. Installing an sdist runs its build code.
- requirements.txt is parsed here, not by pip, and only plain `name[extras] specifier ; marker`
  lines are accepted. A requirements file may contain pip options, and options such as
  `--no-binary :all:` or `--index-url` would override ours. The accepted requirements are
  passed to pip as arguments, so this container doesn't see the PR's files at all.
- `--isolated --index-url PYPI_INDEX`: pip ignores config files and PIP_* variables
  and downloads only from PyPI.
"""

import asyncio
import contextlib
import logging
import os
import re
import stat
from pathlib import Path

import docker
import requests
from docker.errors import DockerException, ImageNotFound
from docker.models.containers import Container
from docker.types import Mount
from packaging.requirements import InvalidRequirement, Requirement

from reviewer.sandbox.docker_helpers import (
    SANDBOX_IMAGE,
    SANDBOX_LABELS,
    SANDBOX_USER,
    UMASK_000,
    log_tail,
    require_local_image,
)
from reviewer.sandbox.data_models import DEFAULT_LIMITS, Limits, SandboxError

logger = logging.getLogger(__name__)

PYPI_INDEX = "https://pypi.org/simple"
MAX_REQUIREMENTS_BYTES = 64 * 1024
MAX_REQUIREMENTS = 200

_COMMENT = re.compile(r"(^|\s)#.*$")  # pip's rule: '#' at the start or after whitespace


class UnsafeRequirementsError(SandboxError):
    """requirements.txt contains something other than plain PyPI requirements."""


class DependenciesTooLargeError(SandboxError):
    """The installed dependencies are bigger than Limits.max_deps_bytes."""


async def install_deps(src: Path, deps: Path, *, limits: Limits = DEFAULT_LIMITS, image: str = SANDBOX_IMAGE) -> list[str]:
    """Install the requirements in `src/requirements.txt` into the empty directory `deps`.

    Returns the requirements installed, or [] if there is no requirements.txt.
    """
    text = _read_requirements(src)
    if text is None:
        return []
    requirements = check_requirements(text)
    if not requirements:
        return []
    if not deps.is_dir() or any(deps.iterdir()):
        raise ValueError(f"deps must be an empty directory: {deps}")

    await asyncio.to_thread(_run_pip_container, image, requirements, deps, limits)

    size = await asyncio.to_thread(_tree_size, deps)
    if size > limits.max_deps_bytes:
        raise DependenciesTooLargeError(f"dependencies take {size} bytes, over the {limits.max_deps_bytes}-byte cap")
    logger.info("Installed %d requirements (%d bytes) into %s", len(requirements), size, deps)
    return requirements


def check_requirements(text: str) -> list[str]:
    """The requirements in a requirements.txt, normalised. Raises UnsafeRequirementsError for anything else.

    Accepted: `name`, `name[extra]==1.2`, `name>=1 ; python_version >= "3.10"`, comments,
    blank lines, and `--hash=...` after a requirement (dropped: see below).
    Refused: any line starting with `-` (pip options, `-r` includes, `-e`), direct
    references (`name @ https://...`), bare URLs or paths, and `\\` line continuations.

    Hashes are dropped instead of refused, so files from `pip-compile --generate-hashes`
    still work. They would only protect against a tampered wheel, and the PR's own
    code runs in the test container anyway, so a tampered wheel gives an attacker nothing new.
    """
    requirements: list[str] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = _COMMENT.sub("", raw).strip()
        if not line:
            continue
        if line.endswith("\\"):
            raise UnsafeRequirementsError(f"line {number}: line continuations are not supported")
        if line.startswith("-"):
            raise UnsafeRequirementsError(f"line {number}: pip options are not allowed: {line[:80]!r}")

        spec, *options = line.split(" --")
        if any(not option.startswith("hash") for option in options):
            raise UnsafeRequirementsError(f"line {number}: only --hash may follow a requirement: {line[:80]!r}")
        try:
            requirement = Requirement(spec.strip())
        except InvalidRequirement as err:
            raise UnsafeRequirementsError(f"line {number}: not a plain requirement: {line[:80]!r}") from err
        if requirement.url:
            raise UnsafeRequirementsError(f"line {number}: direct URL references are not allowed: {line[:80]!r}")

        requirements.append(str(requirement))
        if len(requirements) > MAX_REQUIREMENTS:
            raise UnsafeRequirementsError(f"more than {MAX_REQUIREMENTS} requirements")
    return requirements


def _read_requirements(src: Path) -> str | None:
    """The text of `src/requirements.txt`, or None if it doesn't exist. Read on the host, so checked first."""
    path = src / "requirements.txt"
    try:
        info = path.lstat()  # lstat: a symlink is reported as a symlink, not followed
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise UnsafeRequirementsError("requirements.txt is not a regular file")
    if info.st_size > MAX_REQUIREMENTS_BYTES:
        raise UnsafeRequirementsError(f"requirements.txt is over {MAX_REQUIREMENTS_BYTES} bytes")
    return path.read_text(encoding="utf-8", errors="replace")


def _run_pip_container(image: str, requirements: list[str], deps: Path, limits: Limits) -> None:
    """Run pip in a container that can reach the network but sees no PR files. Blocking: call it in a thread."""
    # The container runs as uid 10001, so the files it creates are owned by 10001
    # on the host. With umask 000 and a 0777 `deps`, the host user can still
    # delete them. `deps` is inside a 0700 directory, so no other host user can reach it.
    deps.chmod(0o777)
    command = [
        *UMASK_000,
        "python", "-m", "pip", "install",
        "--isolated", "--no-input", "--disable-pip-version-check", "--no-cache-dir", "--progress-bar", "off",
        "--only-binary=:all:", "--index-url", PYPI_INDEX,
        "--target", "/deps",
        "--", *requirements,
    ]

    try:
        client = docker.from_env()
    except DockerException as err:
        raise SandboxError(f"cannot connect to the docker daemon: {err}") from err

    container: Container | None = None
    try:
        require_local_image(client, image)
        container = client.containers.run(
            image,
            command,
            detach=True,
            labels=SANDBOX_LABELS,
            network_mode="bridge",  # the test container has no network
            read_only=True,
            tmpfs={"/tmp": f"rw,noexec,nosuid,size={limits.install_tmp}"},
            cap_drop=["ALL"],
            security_opt=["no-new-privileges"],
            user=SANDBOX_USER,
            mem_limit=limits.install_memory,
            memswap_limit=limits.install_memory,  # same value: no swap
            nano_cpus=limits.nano_cpus,
            pids_limit=limits.pids_limit,
            mounts=[Mount(target="/deps", source=str(deps.resolve()), type="bind", read_only=False)],
        )
        assert container is not None  # detach=True returns a Container
        try:
            result = container.wait(timeout=limits.install_timeout)
        except requests.exceptions.RequestException as err:  # what wait() raises on timeout
            with contextlib.suppress(DockerException):
                container.kill()
            raise SandboxError(
                f"dependency install timed out after {limits.install_timeout} s\n{log_tail(container)}"
            ) from err

        status = result.get("StatusCode", -1)
        if status != 0:
            raise SandboxError(f"pip install failed (exit {status}):\n{log_tail(container)}")
    except ImageNotFound as err:
        raise SandboxError(f"image {image!r} not found: docker build -t {image} reviewer/sandbox/") from err
    except DockerException as err:
        raise SandboxError(f"docker error during dependency install: {err}") from err
    finally:
        if container is not None:
            with contextlib.suppress(DockerException):
                container.remove(force=True)
        client.close()


def _tree_size(root: Path) -> int:
    """Total size of the files under `root`. Symlinks are counted as links, not followed."""
    total = 0
    for dirpath, _, filenames in os.walk(root):  # os.walk does not enter symlinked directories
        for name in filenames:
            total += os.lstat(os.path.join(dirpath, name)).st_size
    return total
