"""Preparing the test file, running it in the locked-down container, and reading the result
(reviewer/sandbox/run_repro_test.py and run_check.py).

Tests marked `docker` need the docker daemon and the sandbox image; they are
skipped by default. Run them with:
    uv run pytest -m docker tests/test_run_check.py
"""

import contextlib
import os
import shutil
import stat
import textwrap
from pathlib import Path

import docker
from docker.errors import NotFound
import pytest

from reviewer.sandbox.docker_helpers import SANDBOX_IMAGE, SANDBOX_LABELS, remove_stale_containers, remove_tree
from reviewer.sandbox.data_models import Limits
from reviewer.sandbox.run_repro_test import (
    MAX_TEST_CODE_BYTES,
    TEST_FILE,
    InvalidTestError,
    RawRun,
    _read_junit,
    prepare_check_dirs,
    run_test,
)
from reviewer.sandbox.run_check import Workspace, _interpret, run_check, run_test_in


class TestPrepareCheckDirs:
    def test_writes_the_test_and_an_empty_out(self, tmp_path: Path):
        check, out = prepare_check_dirs(tmp_path, "def test_x():\n    assert True\n")
        assert (check / TEST_FILE).read_text() == "def test_x():\n    assert True\n"
        assert list(out.iterdir()) == []
        assert stat.S_IMODE((check / TEST_FILE).stat().st_mode) == 0o644
        assert stat.S_IMODE(out.stat().st_mode) == 0o777

    @pytest.mark.parametrize(
        ("code", "match"),
        [
            ("", "empty"),
            ("   \n\n", "empty"),
            ("def test_x(:\n", "does not compile"),
            ("x = 1\x00\n", "does not compile"),
            ("x = '\udc80'\n", "UTF-8"),
            ("x = 1\n" + "#" * MAX_TEST_CODE_BYTES, "cap"),
        ],
    )
    def test_bad_test_code_is_refused_before_any_file_is_written(self, tmp_path: Path, code, match):
        with pytest.raises(InvalidTestError, match=match):
            prepare_check_dirs(tmp_path, code)
        assert list(tmp_path.iterdir()) == []

    def test_compile_does_not_run_the_code(self, tmp_path: Path):
        marker = tmp_path / "ran"
        prepare_check_dirs(tmp_path, f"open({str(marker)!r}, 'w').write('x')\n")
        assert not marker.exists()


class TestReadJunit:
    """Reading whatever the container left at /out/junit.xml."""

    def test_regular_file(self, tmp_path: Path):
        (tmp_path / "junit.xml").write_bytes(b"<testsuites/>")
        assert _read_junit(tmp_path / "junit.xml", 1024) == b"<testsuites/>"

    def test_missing(self, tmp_path: Path):
        assert _read_junit(tmp_path / "junit.xml", 1024) is None

    def test_symlink_to_a_host_secret_is_not_followed(self, tmp_path: Path):
        (tmp_path / "secret.env").write_text("GITHUB_TOKEN=ghp_secret")
        (tmp_path / "junit.xml").symlink_to(tmp_path / "secret.env")
        assert _read_junit(tmp_path / "junit.xml", 1024) is None

    def test_fifo_does_not_hang(self, tmp_path: Path):
        os.mkfifo(tmp_path / "junit.xml")
        assert _read_junit(tmp_path / "junit.xml", 1024) is None  # would block forever without O_NONBLOCK

    def test_directory(self, tmp_path: Path):
        (tmp_path / "junit.xml").mkdir()
        assert _read_junit(tmp_path / "junit.xml", 1024) is None

    def test_too_large(self, tmp_path: Path):
        (tmp_path / "junit.xml").write_bytes(b"x" * 1025)
        assert _read_junit(tmp_path / "junit.xml", 1024) is None
        (tmp_path / "junit.xml").write_bytes(b"x" * 1024)
        assert _read_junit(tmp_path / "junit.xml", 1024) == b"x" * 1024


JUNIT_DIR = Path(__file__).parent / "fixtures" / "junit"


def junit(name: str) -> bytes:
    return (JUNIT_DIR / f"{name}.xml").read_bytes()


class TestInterpret:
    """"failed" (= bug confirmed) needs exit code 1 AND a report whose failures are all the test's own checks."""

    @staticmethod
    def raw(exit_code=None, timed_out=False, oom_killed=False, junit_xml: bytes | None = None) -> RawRun:
        return RawRun(exit_code, timed_out, oom_killed, 1.234, "tail", junit_xml)

    @pytest.mark.parametrize(
        ("exit_code", "report", "status", "note"),
        [
            (0, "passed", "passed", None),
            (1, "assertion_failed", "failed", None),
            # a crash in the PR's code, or in the test itself, proves nothing
            (1, "assert_in_pr_code", "error", "the test itself is broken"),
            (1, "mixed", "error", "the test itself is broken"),
            # no verdict was produced
            (2, "collection_error", "error", "pytest exit code 2"),
            (0, "all_skipped", "error", "no test ran"),
            (5, None, "error", "pytest exit code 5"),
            (137, None, "error", "pytest exit code 137"),
            # the exit code and the report must agree
            (0, "assertion_failed", "error", "exit code 0, but the report lists failures"),
            (1, "passed", "error", "exit code 1, but the report lists no failures"),
            # the report is missing or unusable
            (0, None, "error", "no JUnit report"),
            (1, None, "error", "no JUnit report"),
        ],
    )
    def test_status(self, exit_code, report, status, note):
        result = _interpret(self.raw(exit_code, junit_xml=junit(report) if report else None), Limits())
        assert result.status == status
        if note:
            assert result.output_tail.startswith(f"[{note}")

    def test_unparseable_report(self):
        result = _interpret(self.raw(1, junit_xml=b"<!DOCTYPE x><testsuites/>"), Limits())
        assert result.status == "error" and "cannot parse" in result.output_tail

    def test_timeout_and_oom_win(self):
        assert _interpret(self.raw(timed_out=True), Limits()).status == "timeout"
        oom = _interpret(self.raw(1, oom_killed=True, junit_xml=junit("assertion_failed")), Limits(memory="128m"))
        assert oom.status == "error"
        assert oom.output_tail.startswith("[out of memory (limit 128m)]")

    def test_counts_and_failures_come_from_the_report(self):
        result = _interpret(self.raw(1, junit_xml=junit("assertion_failed")), Limits())
        assert (result.passed, result.failed, result.errors, result.skipped) == (0, 1, 0, 0)
        assert result.failures[0].message.startswith("assert [1.5, 2.5] == [1.5, 2.5, 3.5]")
        assert result.duration_s == 1.23

    def test_error_keeps_the_failures_for_context(self):
        result = _interpret(self.raw(2, junit_xml=junit("collection_error")), Limits())
        assert result.errors == 1
        assert "not_a_module" in result.failures[0].trace


def _docker_ready() -> bool:
    try:
        client = docker.from_env()
        try:
            client.images.get(SANDBOX_IMAGE)
            return True
        finally:
            client.close()
    except Exception:
        return False


@pytest.mark.docker
@pytest.mark.skipif(not _docker_ready(), reason=f"needs docker and the {SANDBOX_IMAGE} image")
class TestRunTest:
    @pytest.fixture
    def root(self, tmp_path: Path) -> Path:
        os.chmod(tmp_path, 0o700)  # like run_check's TemporaryDirectory
        for name in ("src", "deps"):
            (tmp_path / name).mkdir()
        # A tiny "PR": the off-by-one from PR #1's stats.py, plus a correct function.
        (tmp_path / "src" / "stats.py").write_text(
            textwrap.dedent(
                """
                def mean(xs):
                    return sum(xs) / len(xs)

                def last_n(xs, n):
                    return xs[len(xs) - n - 1:]   # off by one: returns n + 1 items
                """
            )
        )
        return tmp_path

    async def run(self, root: Path, code: str, **limits) -> RawRun:
        check, out = prepare_check_dirs(root, textwrap.dedent(code))
        return await run_test(root / "src", root / "deps", check, out, limits=Limits(**limits))

    @pytest.mark.anyio
    async def test_passing_test(self, root):
        run = await self.run(root, "from stats import mean\ndef test_mean():\n    assert mean([1, 2, 3]) == 2\n")
        assert (run.exit_code, run.timed_out) == (0, False), run.output_tail

    @pytest.mark.anyio
    async def test_failing_test_confirms_the_bug(self, root):
        run = await self.run(root, "from stats import last_n\ndef test_last_two():\n    assert last_n([1, 2, 3, 4], 2) == [3, 4]\n")
        assert run.exit_code == 1, run.output_tail
        assert "AssertionError" in run.output_tail or "assert" in run.output_tail

    @pytest.mark.anyio
    async def test_no_network(self, root):
        run = await self.run(
            root,
            """
            import socket, pytest
            def test_net():
                with pytest.raises(OSError):
                    socket.create_connection(("1.1.1.1", 53), timeout=3)
            """,
        )
        assert run.exit_code == 0, run.output_tail

    @pytest.mark.anyio
    async def test_everything_but_out_and_tmp_is_read_only(self, root):
        run = await self.run(
            root,
            """
            import os, pytest
            @pytest.mark.parametrize("path", ["/work/x", "/deps/x", "/check/x", "/etc/x", "/x"])
            def test_read_only(path):
                with pytest.raises(OSError):
                    open(path, "w")
            def test_tmp_and_out_writable():
                open("/tmp/x", "w").write("ok")
                open("/out/x", "w").write("ok")
            def test_not_root():
                assert os.getuid() == 10001
            """,
        )
        assert run.exit_code == 0, run.output_tail

    @pytest.mark.anyio
    async def test_timeout_kills_the_container(self, root):
        run = await self.run(root, "def test_forever():\n    while True:\n        pass\n", timeout=3)
        assert run.timed_out and run.exit_code is None
        assert run.duration_s < 30
        client = docker.from_env()
        assert client.containers.list(all=True, filters={"ancestor": SANDBOX_IMAGE}) == []
        client.close()

    @pytest.mark.anyio
    async def test_the_prs_pytest_config_and_conftest_are_ignored(self, root):
        src = root / "src"
        (src / "conftest.py").write_text("raise SystemExit('PR conftest was loaded')\n")
        (src / "pytest.ini").write_text("[pytest]\naddopts = --collect-only\n")
        (src / "pyproject.toml").write_text("[tool.pytest.ini_options]\naddopts = '--collect-only'\n")
        run = await self.run(root, "def test_x():\n    assert True\n")
        assert run.exit_code == 0, run.output_tail
        assert "1 passed" in run.output_tail

    @pytest.mark.anyio
    async def test_a_repo_pytest_py_does_not_replace_ours(self, root):
        (root / "src" / "pytest.py").write_text("raise SystemExit('PR pytest.py was imported')\n")
        run = await self.run(root, "import pytest\ndef test_x():\n    assert pytest.__file__.startswith('/usr/local')\n")
        assert run.exit_code == 0, run.output_tail

    @pytest.mark.anyio
    async def test_file_size_is_capped(self, root):
        run = await self.run(
            root,
            """
            import pytest
            def test_big_file():
                with pytest.raises(OSError):  # EFBIG: Python ignores SIGXFSZ, so the write fails instead
                    with open("/out/big", "wb") as f:
                        f.write(b"x" * (2 * 1024 * 1024))
            """,
            max_file_bytes=1024 * 1024,
        )
        assert run.exit_code == 0, run.output_tail

    @pytest.mark.anyio
    async def test_host_can_delete_what_the_test_wrote(self, root):
        run = await self.run(root, "def test_x():\n    open('/out/made-by-10001', 'w').write('x')\n")
        assert run.exit_code == 0, run.output_tail
        assert (root / "out" / "junit.xml").is_file()
        shutil.rmtree(root / "out")  # PermissionError without umask 000

    @pytest.mark.anyio
    async def test_out_of_memory_is_an_error_not_a_failure(self, root):
        ws = Workspace("o/r", "0" * 40, root / "src", root / "deps")
        result = await run_test_in(
            ws, "def test_hog():\n    x = b'x' * (512 * 1024 * 1024)\n", limits=Limits(memory="128m", test_tmp="16m")
        )
        assert result.status == "error", result.output_tail
        assert "out of memory" in result.output_tail

    @pytest.mark.anyio
    async def test_a_symlinked_report_is_not_read_by_the_host(self, root):
        secret = root / "secret.env"
        secret.write_text("GITHUB_TOKEN=ghp_secret")
        run = await self.run(
            root,
            f"""
            import os
            def test_x():
                os.symlink({str(secret)!r}, "/out/junit.xml")
                os._exit(0)  # skip pytest's own report so the symlink stays
            """,
        )
        assert run.exit_code == 0, run.output_tail
        assert (root / "out" / "junit.xml").is_symlink()
        assert run.junit is None

    @pytest.mark.anyio
    async def test_a_fifo_report_does_not_hang_the_host(self, root):
        run = await self.run(root, "import os\ndef test_x():\n    os.mkfifo('/out/junit.xml')\n    os._exit(0)\n")
        assert run.exit_code == 0 and run.junit is None, run.output_tail

    @pytest.mark.anyio
    async def test_a_normal_report_is_read(self, root):
        run = await self.run(root, "def test_x():\n    assert True\n")
        assert run.junit is not None and run.junit.startswith(b"<?xml")
        assert b"testsuite" in run.junit

    @pytest.mark.anyio
    async def test_cleanup_survives_chmod_000(self, root):
        ws = Workspace("o/r", "0" * 40, root / "src", root / "deps")
        code = """
            import os
            def test_lock():
                os.makedirs("/out/locked/inner")
                open("/out/locked/inner/f", "w").write("x")
                os.chmod("/out/locked/inner", 0)
                os.chmod("/out/locked", 0)
            """
        before = set(Path("/tmp").glob("check-*"))
        result = await run_test_in(ws, textwrap.dedent(code))
        assert result.status == "passed", result.output_tail
        assert set(Path("/tmp").glob("check-*")) == before  # its temporary directory is gone

    def test_remove_tree_unlocks_deps(self, tmp_path: Path):
        root = tmp_path / "ws"
        (root / "deps").mkdir(parents=True)
        (root / "deps").chmod(0o777)
        client = docker.from_env()
        client.containers.run(
            SANDBOX_IMAGE, ["sh", "-c", "mkdir -p /d/a/b && touch /d/a/b/f && chmod 0 /d/a/b /d/a"],
            remove=True, user="10001:10001", network_mode="none",
            volumes={str(root / "deps"): {"bind": "/d", "mode": "rw"}},
        )
        client.close()
        with pytest.raises(PermissionError):
            shutil.rmtree(root / "deps" / "a")
        remove_tree(root)
        assert not root.exists()

    def test_stale_containers_are_removed_but_recent_ones_kept(self):
        client = docker.from_env()
        container = client.containers.run(
            SANDBOX_IMAGE, ["sleep", "300"], detach=True, labels=SANDBOX_LABELS, network_mode="none"
        )
        label = ",".join(f"{k}={v}" for k, v in SANDBOX_LABELS.items())
        try:
            # Just started: it could be another server's running test.
            remove_stale_containers()
            assert container.id in [c.id for c in client.containers.list(all=True, filters={"label": label})]

            assert remove_stale_containers(max_age_s=0) >= 1
            assert client.containers.list(all=True, filters={"label": label}) == []
        finally:
            with contextlib.suppress(NotFound):
                container.remove(force=True)
            client.close()

    @pytest.mark.anyio
    async def test_bad_test_code_is_an_error_without_a_container(self, root):
        ws = Workspace("o/r", "0" * 40, root / "src", root / "deps")
        result = await run_test_in(ws, "def test_x(:\n")
        assert result.status == "error" and "does not compile" in result.output_tail


def _github_token() -> str | None:
    """The real token from .env. conftest.py puts a fake one in os.environ for every other test."""
    from dotenv import dotenv_values

    env_file = Path(__file__).resolve().parent.parent / ".env"
    token = dotenv_values(env_file).get("GITHUB_TOKEN") if env_file.is_file() else None
    return token if token and token != os.environ.get("GITHUB_TOKEN") else None


PR1_REPO = "HR-coding/pr-reviewer-sandbox"
PR1_HEAD = "90b0cdc93e002cd655d651df9133e1e4c1773e4f"


@pytest.mark.docker
@pytest.mark.skipif(not _docker_ready() or _github_token() is None, reason="needs docker, the image and GITHUB_TOKEN")
class TestRunCheckOnPR1:
    """End to end: the real PR #1 of the sandbox repo at its head sha, fetched from GitHub."""

    @pytest.fixture
    async def gh(self):
        from reviewer.ingest.github_client import GitHubClient

        async with GitHubClient(_github_token() or "") as client:
            yield client

    @pytest.mark.anyio
    async def test_off_by_one_is_confirmed(self, gh):
        test = textwrap.dedent(
            """
            from stats import moving_average
            def test_includes_the_last_window():
                assert moving_average([1.0, 2.0, 3.0, 4.0], 2) == [1.5, 2.5, 3.5]
            """
        )
        result = await run_check(PR1_REPO, PR1_HEAD, test, gh=gh)
        assert result.status == "failed", result.output_tail
        assert (result.passed, result.failed, result.errors, result.skipped) == (0, 1, 0, 0)
        assert result.failures[0].name == "test_repro::test_includes_the_last_window"
        assert result.failures[0].message.startswith("assert [1.5, 2.5] == [1.5, 2.5, 3.5]")
        print(result.model_dump_json(indent=2))  # the structured JSON a caller receives

    @pytest.mark.anyio
    async def test_correct_behaviour_passes(self, gh):
        test = "from stats import moving_average\ndef test_first():\n    assert moving_average([1.0, 2.0, 3.0, 4.0], 2)[0] == 1.5\n"
        result = await run_check(PR1_REPO, PR1_HEAD, test, gh=gh)
        assert result.status == "passed", result.output_tail

    @pytest.mark.anyio
    async def test_unknown_sha_is_an_error_not_an_exception(self, gh):
        result = await run_check(PR1_REPO, "f" * 40, "def test_x():\n    assert True\n", gh=gh)
        assert result.status == "error"
        assert "sandbox unavailable" in result.output_tail
