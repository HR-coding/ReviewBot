"""Verify one suspected bug by running a bot-written test against the PR's code.

    run_check(repo, head_sha, test_code) -> CheckResult

Both inputs are hostile: the PR's code, and the test (an LLM wrote it after
reading attacker-controlled text). The steps, each in its own module:

    download_source.py       download the tarball at head_sha and extract it safely
    install_dependencies.py  install the PR's dependencies (network on, binary wheels only)
    run_repro_test.py        run the test (network off, read-only, no capabilities, limits)
    parse_junit.py           turn pytest's JUnit XML report into counts and failures (untrusted)
    docker_helpers.py        Docker settings and cleanup shared by both containers
    data_models.py           limits, results and the base error

A workspace (source + dependencies) is prepared once per commit and shared by
every test on it; each test runs in a fresh container.
"""

import asyncio
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path

from reviewer.github import GitHubAPIError, GitHubClient
from reviewer.sandbox.docker_helpers import SANDBOX_IMAGE, remove_tree
from reviewer.sandbox.install_dependencies import install_deps
from reviewer.sandbox.data_models import DEFAULT_LIMITS, CheckResult, CheckStatus, Limits, SandboxError
from reviewer.sandbox.parse_junit import InvalidReportError, JUnitReport, parse_junit
from reviewer.sandbox.run_repro_test import TEST_FILE, InvalidTestError, RawRun, prepare_check_dirs, run_test
from reviewer.sandbox.download_source import fetch_source

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Workspace:
    """A PR's source and installed dependencies, prepared once and shared by every check on it.

    Both are mounted read-only in the test container, so no test can change what the next one sees.
    """

    repo: str
    head_sha: str
    src: Path
    deps: Path


async def prepare_workspace(
    repo: str, head_sha: str, root: Path, *, gh: GitHubClient, limits: Limits = DEFAULT_LIMITS, image: str = SANDBOX_IMAGE
) -> Workspace:
    """Download, extract and install once; every check on this commit reuses the result.

    `root` must be an empty directory owned by the caller, who deletes it with
    remove_tree() when the review is over. Raises like fetch_source / install_deps.
    """
    src = root / "src"
    deps = root / "deps"
    src.mkdir()
    deps.mkdir()
    await fetch_source(repo, head_sha, src, gh=gh, limits=limits)
    await install_deps(src, deps, limits=limits, image=image)
    return Workspace(repo, head_sha, src, deps)


async def run_test_in(
    workspace: Workspace,
    test_code: str,
    *,
    tmp_root: Path | None = None,
    limits: Limits = DEFAULT_LIMITS,
    image: str = SANDBOX_IMAGE,
) -> CheckResult:
    """Run one test against a prepared workspace, in a fresh container. Raises SandboxError only for docker problems.

    A fresh container per test keeps the evidence independent: one test's
    leftovers (processes, /tmp files, a rewritten report) can't reach the next.
    The test's files go in a new directory inside `tmp_root` (the system temp
    directory if None) and are deleted afterwards.
    """
    root = Path(tempfile.mkdtemp(prefix="check-", dir=tmp_root))  # 0700
    try:
        try:
            check, out = prepare_check_dirs(root, test_code)
        except InvalidTestError as err:
            return error_result(str(err))
        raw = await run_test(workspace.src, workspace.deps, check, out, limits=limits, image=image)
        return _interpret(raw, limits)
    finally:
        await asyncio.to_thread(remove_tree, root, image=image)


async def run_check(
    repo: str, head_sha: str, test_code: str, *, gh: GitHubClient, limits: Limits = DEFAULT_LIMITS, image: str = SANDBOX_IMAGE
) -> CheckResult:
    """One-off check: prepare a workspace, run one test in it, clean up.

    Never raises for problems the PR or the environment causes (unsafe archive,
    bad requirements, failed install, docker down, GitHub errors): those come
    back as status="error" with the reason in output_tail, so the finding is
    reported as unverified and the review still goes out. A bad repo or sha
    (ValueError) is a bug in the caller and still raises.

    To run several tests on the same commit, call prepare_workspace once and
    run_test_in for each test instead.
    """
    root = Path(tempfile.mkdtemp(prefix="run-check-"))  # 0700
    try:
        try:
            workspace = await prepare_workspace(repo, head_sha, root, gh=gh, limits=limits, image=image)
            return await run_test_in(workspace, test_code, limits=limits, image=image)
        except (SandboxError, GitHubAPIError) as err:
            logger.warning("run_check %s@%s: %s", repo, head_sha[:7], err)
            return error_result(f"sandbox unavailable: {err}")
    finally:
        await asyncio.to_thread(remove_tree, root, image=image)


def _interpret(raw: RawRun, limits: Limits) -> CheckResult:
    """Turn the raw container outcome and its JUnit report into a CheckResult.

    "failed" means the bug is confirmed, so it needs all of these:
    - pytest exited with 1 (tests ran, some failed);
    - the report parses, and lists at least one failure and no errors;
    - every failure is the test's own check failing (an assertion, pytest.fail
      or pytest.raises) inside the test file, not a crash such as a NameError.
      An exception escaping from the PR's code counts as a crash too, even an
      AssertionError: a missing dependency or a wrong call can raise there as
      well. To confirm a "crashes on X" bug, the test catches the exception and
      calls pytest.fail.

    "passed" needs exit code 0 and at least one test that ran and passed.
    Anything else says nothing about the bug, so it is "error" or "timeout".
    When the exit code and the report disagree, the run was broken or tampered
    with, which is also "error".
    """
    if raw.timed_out:
        return _result("timeout", raw, f"killed after {limits.timeout} s")
    if raw.oom_killed:
        return _result("error", raw, f"out of memory (limit {limits.memory})")

    report: JUnitReport | None = None
    problem = ""
    if raw.junit is None:
        problem = "no JUnit report"
    else:
        try:
            report = parse_junit(raw.junit, test_file=TEST_FILE)
        except InvalidReportError as err:
            problem = str(err)

    if raw.exit_code not in (0, 1):
        # 2 interrupted (e.g. an import error while collecting), 3 internal error,
        # 4 usage error, 5 no tests collected, 137 killed: no verdict was produced.
        return _result("error", raw, f"pytest exit code {raw.exit_code}", report)
    if report is None:
        return _result("error", raw, problem)

    if raw.exit_code == 0:
        if report.failed or report.errors:
            return _result("error", raw, "exit code 0, but the report lists failures", report)
        if report.passed == 0:
            return _result("error", raw, "no test ran (all skipped or none found)", report)
        return _result("passed", raw, "", report)

    if report.failed == 0 and report.errors == 0:
        return _result("error", raw, "exit code 1, but the report lists no failures", report)
    if report.errors or report.verdict_failures < report.failed:
        return _result("error", raw, "the test itself is broken: it crashed instead of checking", report)
    return _result("failed", raw, "", report)


def _result(status: CheckStatus, raw: RawRun, note: str, report: JUnitReport | None = None) -> CheckResult:
    tail = f"[{note}]\n{raw.output_tail}" if note else raw.output_tail
    return CheckResult(
        status=status,
        passed=report.passed if report else 0,
        failed=report.failed if report else 0,
        errors=report.errors if report else 0,
        skipped=report.skipped if report else 0,
        failures=report.failures if report else [],
        duration_s=round(raw.duration_s, 2),
        output_tail=tail[-2048:],
    )


def error_result(reason: str) -> CheckResult:
    """A CheckResult with status="error" and no test counts: no verdict could be produced."""
    return CheckResult(
        status="error", passed=0, failed=0, errors=0, skipped=0, failures=[], duration_s=0.0, output_tail=reason[-2048:]
    )
