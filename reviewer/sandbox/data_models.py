"""Types shared by the sandbox modules: limits, results and the base error."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel


@dataclass(frozen=True, slots=True)
class Limits:
    """Resource caps for one check."""

    # Downloading and extracting the source
    max_tarball_bytes: int = 50 * 1024 * 1024  # compressed download
    max_unpacked_bytes: int = 200 * 1024 * 1024  # sum of file sizes after extraction (gzip bombs)
    max_files: int = 20_000  # archive entries, checked while reading

    # Both containers
    nano_cpus: int = 1_000_000_000  # 1 CPU (units of 10^-9 CPUs)
    pids_limit: int = 64

    # Install container (pip, network on)
    install_timeout: int = 300  # seconds
    install_memory: str = "2g"  # includes /tmp: tmpfs pages count against the memory limit
    install_tmp: str = "1g"  # pip builds the whole --target tree in /tmp before moving it to /deps
    max_deps_bytes: int = 1024 * 1024 * 1024  # size of /deps after the install

    # Test container (pytest, network off)
    memory: str = "512m"
    timeout: int = 120  # seconds
    test_tmp: str = "64m"  # /tmp tmpfs (counts against `memory`)
    max_file_bytes: int = 16 * 1024 * 1024  # RLIMIT_FSIZE: no single file written can exceed this
    max_open_files: int = 256  # RLIMIT_NOFILE


DEFAULT_LIMITS = Limits()

CheckStatus = Literal["failed", "passed", "error", "timeout"]


class Failure(BaseModel):
    """One failing test from the JUnit report."""

    name: str
    message: str
    trace: str  # truncated


class CheckResult(BaseModel):
    """The outcome of one check, returned to the caller as JSON.

    status:
        failed   the test ran and an assertion failed: the suspected bug is real
        passed   the test ran and passed: the bug is not confirmed
        error    the test could not produce a verdict (bad test, OOM, install failed, ...)
        timeout  the test was killed after the time limit
    """

    status: CheckStatus
    passed: int
    failed: int
    errors: int
    skipped: int
    failures: list[Failure]
    duration_s: float
    output_tail: str  # last ~2 KB of container output, or the reason for an error


class SandboxError(Exception):
    """The sandbox could not be set up or run (not a test result)."""
