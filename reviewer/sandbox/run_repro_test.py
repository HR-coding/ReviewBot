"""Run one bot-written test against a PR's code, in a container with no network.

The PR's code runs inside the same pytest process as the test, so everything
the container produces (exit code, logs, junit.xml) is untrusted. Security
comes from the container's limits; the pytest flags only stop an ordinary repo
from changing how our runner behaves by accident.
"""

import asyncio
import contextlib
import logging
import os
import stat
import time
from dataclasses import dataclass
from pathlib import Path

import docker
import requests
from docker.errors import DockerException, ImageNotFound
from docker.models.containers import Container
from docker.types import Mount, Ulimit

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

TEST_FILE = "test_repro.py"
MAX_TEST_CODE_BYTES = 64 * 1024
MAX_JUNIT_BYTES = 1024 * 1024

# The in-container kill comes this many seconds after the host's own timeout.
# The host normally kills first; this one only fires if the bot died mid-run
# and nobody is left to send the kill.
CONTAINER_TIMEOUT_GRACE_S = 10


class InvalidTestError(SandboxError):
    """The test code is empty, too large, or not valid Python. No container was started."""


@dataclass(frozen=True, slots=True)
class RawRun:
    """What came out of the test container, before any interpretation."""

    exit_code: int | None  # pytest's exit code; None if the container was killed on timeout
    timed_out: bool
    oom_killed: bool
    duration_s: float  # includes container start-up (~0.5 s)
    output_tail: str  # last 2 KB of stdout + stderr
    junit: bytes | None  # /out/junit.xml as read by the host; None if missing or refused


def validate_test_code(test_code: str) -> bytes:
    """The test as UTF-8 bytes, or InvalidTestError if it is empty, too big, or doesn't compile.

    compile() only parses, it doesn't run anything, so a syntax error is
    reported without starting a container.
    """
    if not test_code.strip():
        raise InvalidTestError("test_code is empty")
    try:
        encoded = test_code.encode("utf-8")
    except UnicodeEncodeError as err:  # lone surrogates in the LLM's output
        raise InvalidTestError(f"test_code is not valid UTF-8 text: {err}") from err
    if len(encoded) > MAX_TEST_CODE_BYTES:
        raise InvalidTestError(f"test_code is {len(encoded)} bytes, over the {MAX_TEST_CODE_BYTES}-byte cap")
    try:
        compile(test_code, TEST_FILE, "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError) as err:  # ValueError: NUL bytes; RecursionError: deep nesting
        raise InvalidTestError(f"test_code does not compile: {err}") from err
    return encoded


def prepare_check_dirs(root: Path, test_code: str) -> tuple[Path, Path]:
    """Create `root/check/test_repro.py` and an empty `root/out`. Returns (check, out).

    `root` is a fresh 0700 temporary directory. The test is written there, never
    into the PR's source: the source is attacker-controlled, and an entry with
    the right name could be a symlink that our write would follow.
    Raises InvalidTestError (see validate_test_code) before creating anything.
    """
    encoded = validate_test_code(test_code)
    check = root / "check"
    out = root / "out"
    check.mkdir()
    out.mkdir()
    test = check / TEST_FILE
    with open(test, "xb") as file:  # "x": fail if the file already exists
        file.write(encoded)

    # Inside the container the test runs as uid 10001, which owns none of these.
    test.chmod(0o644)  # readable by 10001
    check.chmod(0o755)  # mounted read-only anyway
    out.chmod(0o777)  # 10001 must create junit.xml here; with umask 000 the host can delete it
    return check, out


async def run_test(
    src: Path, deps: Path, check: Path, out: Path, *, limits: Limits = DEFAULT_LIMITS, image: str = SANDBOX_IMAGE
) -> RawRun:
    """Run /check/test_repro.py against the PR's code in the locked-down container."""
    return await asyncio.to_thread(_run_test_container, image, src, deps, check, out, limits)


def _test_command(limits: Limits) -> list[str]:
    """The test container's command.

    timeout -s KILL N     the container kills its own test even if the bot is gone
    -P                    don't put the working directory at the front of sys.path
    -c /dev/null          ignore the PR's pytest.ini / pyproject.toml / tox.ini / setup.cfg (addopts...)
    --rootdir /check      conftest.py files are looked for in /check only: /work/conftest.py is never loaded
    -o pythonpath=/work   the PR's modules are importable; added after pytest itself has been imported
    -p no:cacheprovider   don't write .pytest_cache (every mount but /out is read-only)
    """
    return [
        *UMASK_000,
        "timeout", "-s", "KILL", str(limits.timeout + CONTAINER_TIMEOUT_GRACE_S),
        "python", "-P", "-m", "pytest", f"/check/{TEST_FILE}",
        "-c", "/dev/null",
        "--rootdir", "/check",
        "-o", "pythonpath=/work",
        "-p", "no:cacheprovider",
        "--junitxml", "/out/junit.xml",
        "-q", "--color=no",
    ]


def _run_test_container(image: str, src: Path, deps: Path, check: Path, out: Path, limits: Limits) -> RawRun:
    """Blocking: call it in a thread. Raises SandboxError only for docker problems, never for test outcomes."""
    try:
        client = docker.from_env()
    except DockerException as err:
        raise SandboxError(f"cannot connect to the docker daemon: {err}") from err

    def bind(source: Path, target: str, *, read_only: bool) -> Mount:
        return Mount(target=target, source=str(source.resolve()), type="bind", read_only=read_only)

    container: Container | None = None
    try:
        require_local_image(client, image)
        started = time.monotonic()
        container = client.containers.run(
            image,
            _test_command(limits),
            detach=True,
            labels=SANDBOX_LABELS,
            network_mode="none",  # only a loopback interface: nothing to connect to
            read_only=True,  # root filesystem read-only
            tmpfs={"/tmp": f"rw,noexec,nosuid,size={limits.test_tmp}"},
            cap_drop=["ALL"],
            security_opt=["no-new-privileges"],
            user=SANDBOX_USER,
            mem_limit=limits.memory,
            memswap_limit=limits.memory,  # same value: no swap
            nano_cpus=limits.nano_cpus,
            pids_limit=limits.pids_limit,  # bounds fork bombs
            ulimits=[
                Ulimit(name="fsize", soft=limits.max_file_bytes, hard=limits.max_file_bytes),
                Ulimit(name="nofile", soft=limits.max_open_files, hard=limits.max_open_files),
            ],
            environment={"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},  # no plugins from /deps entry points
            working_dir="/check",  # holds only our file, so nothing in the cwd can shadow a module
            mounts=[
                bind(src, "/work", read_only=True),
                bind(deps, "/deps", read_only=True),
                bind(check, "/check", read_only=True),
                bind(out, "/out", read_only=False),  # the only writable mount
            ],
        )
        assert container is not None  # detach=True returns a Container

        exit_code: int | None = None
        timed_out = False
        try:
            exit_code = container.wait(timeout=limits.timeout).get("StatusCode", -1)
        except requests.exceptions.RequestException:  # what wait() raises on timeout
            timed_out = True
            with contextlib.suppress(DockerException, requests.exceptions.RequestException):
                container.kill()
                container.wait(timeout=10)  # make sure every process is gone before reading /out
        duration_s = time.monotonic() - started

        # The kernel's OOM killer leaves a flag in the container's state.
        # Read it before removing the container: removal deletes that state.
        container.reload()
        oom_killed = bool(container.attrs.get("State", {}).get("OOMKilled"))
        output_tail = log_tail(container)

        # The container has stopped, so nothing can change /out while we read it.
        junit = _read_junit(out / "junit.xml", MAX_JUNIT_BYTES)

        logger.info(
            "Test run finished: exit=%s timed_out=%s oom=%s junit=%s in %.1f s",
            exit_code, timed_out, oom_killed, junit is not None, duration_s,
        )
        return RawRun(exit_code, timed_out, oom_killed, duration_s, output_tail, junit)
    except ImageNotFound as err:
        raise SandboxError(f"image {image!r} not found: docker build -t {image} reviewer/sandbox/") from err
    except DockerException as err:
        raise SandboxError(f"docker error during the test run: {err}") from err
    finally:
        if container is not None:
            with contextlib.suppress(DockerException):
                container.remove(force=True)
        client.close()


def _read_junit(path: Path, max_bytes: int) -> bytes | None:
    """The report the test container left, or None if it is missing or not safe to read.

    Everything in /out was written by the PR's code, so the file can be anything:
    - a symlink to a host file (e.g. our .env): the host would follow it and copy
      the secret into the review. O_NOFOLLOW makes open() fail instead.
    - a FIFO: opening it for reading blocks until a writer appears, i.e. forever.
      O_NONBLOCK makes open() return at once; fstat then rejects it.
    - a directory or device: fstat on the opened descriptor must say regular file.
      Checking the path first (lstat) and then opening it would be a race (CWE-367).
    - huge: refused above max_bytes, and never more than max_bytes + 1 is read.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError as err:  # ELOOP (symlink), EACCES, ...
        logger.warning("Refusing junit report %s: %s", path, err)
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):  # before fdopen, which refuses directories itself
            logger.warning("Refusing junit report %s: not a regular file", path)
            return None
        with os.fdopen(fd, "rb", closefd=False) as file:
            data = file.read(max_bytes + 1)
    finally:
        os.close(fd)
    if len(data) > max_bytes:
        logger.warning("Refusing junit report %s: over %d bytes", path, max_bytes)
        return None
    return data
