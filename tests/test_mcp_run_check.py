"""The run_check tool, called through an in-memory MCP client.

Preparing a workspace and running a test are replaced with fakes, so these
tests need neither Docker nor GitHub. The last class runs the real thing on
the commit configured in .env (E2E_REPO / E2E_HEAD_SHA; marked `docker`).
"""

import asyncio
import textwrap
from pathlib import Path

import httpx
import pytest

from mcp import Client
from reviewer.github import GitHubClient, ResponseTooLargeError
from reviewer.mcp_server.context import MAX_TEST_CONTAINERS
from reviewer.mcp_server.server import create_server
from reviewer.sandbox.data_models import CheckResult, Failure, SandboxError
from reviewer.sandbox.run_check import Workspace
from sandbox_helpers import E2E_HEAD_SHA, E2E_REPO, E2E_SKIP_REASON, e2e_ready, real_github_token

SHA = "a" * 40
TEST = "from stats import mean\n\ndef test_mean_of_empty():\n    assert mean([]) == 0\n"
CONFIRMED = CheckResult(
    status="failed",
    passed=0,
    failed=1,
    errors=0,
    skipped=0,
    failures=[Failure(name="test_repro::test_mean_of_empty", message="ZeroDivisionError", trace="...")],
    duration_s=0.8,
    output_tail="1 failed",
)


class FakeSandbox:
    """Fakes for both steps. `prepare_failures` / `run_failures` are raised in order (None = succeed)."""

    def __init__(self, *, prepare_failures=(), run_failures=(), gated: bool = False) -> None:
        self.prepared: list[tuple[str, str]] = []
        self.runs: list[tuple[Workspace, str, Path]] = []
        self.prepare_failures = list(prepare_failures)
        self.run_failures = list(run_failures)
        self.running = 0
        self.most_running = 0
        self.gate = asyncio.Event()
        if not gated:
            self.gate.set()

    def make_prepare(self, _gh: GitHubClient):
        async def prepare(repo: str, sha: str, root: Path) -> Workspace:
            self.prepared.append((repo, sha))
            if self.prepare_failures and (failure := self.prepare_failures.pop(0)) is not None:
                raise failure
            (root / "src").mkdir()
            (root / "deps").mkdir()
            return Workspace(repo, sha, root / "src", root / "deps")

        return prepare

    async def run_test(self, workspace: Workspace, test_code: str, tmp_root: Path) -> CheckResult:
        self.runs.append((workspace, test_code, tmp_root))
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        try:
            await self.gate.wait()
            if self.run_failures and (failure := self.run_failures.pop(0)) is not None:
                raise failure
            return CONFIRMED
        finally:
            self.running -= 1


def server_with(sandbox: FakeSandbox, base: Path):
    def no_github() -> GitHubClient:
        def refuse(request: httpx.Request) -> httpx.Response:
            raise AssertionError(f"unexpected GitHub request: {request.url}")

        return GitHubClient("test-token", transport=httpx.MockTransport(refuse), max_attempts=1)

    return create_server(
        no_github,
        work_base=base,
        sweep_containers=lambda: 0,
        make_prepare=sandbox.make_prepare,
        run_test=sandbox.run_test,
    )


@pytest.fixture
def base(tmp_path) -> Path:
    return tmp_path / "base"


async def call(client: Client, **arguments):
    return await client.call_tool("run_check", {"repo": "owner/name", "head_sha": SHA, "test_code": TEST, **arguments})


def text_of(result) -> str:
    return result.content[0].text  # type: ignore[union-attr]


@pytest.mark.anyio
class TestRunCheckTool:
    async def test_schema(self, base):
        async with Client(server_with(FakeSandbox(), base), raise_exceptions=True) as client:
            tool = {tool.name: tool for tool in (await client.list_tools()).tools}["run_check"]
        assert set(tool.input_schema["required"]) == {"repo", "head_sha", "test_code"}
        assert tool.output_schema is not None
        assert set(tool.output_schema["required"]) >= {"status", "failures", "output_tail"}
        assert "FAILS if the bug is real" in (tool.description or "")

    async def test_returns_the_check_result_as_structured_output(self, base):
        sandbox = FakeSandbox()
        async with Client(server_with(sandbox, base), raise_exceptions=True) as client:
            result = await call(client)

        assert not result.is_error
        assert CheckResult.model_validate(result.structured_content) == CONFIRMED
        assert sandbox.prepared == [("owner/name", SHA)]
        (workspace, test_code, tmp_root), = sandbox.runs
        assert test_code == TEST
        assert workspace.head_sha == SHA
        assert tmp_root.parent == base  # the test's files go in this server's own directory

    async def test_checks_on_one_commit_share_the_workspace(self, base):
        sandbox = FakeSandbox()
        async with Client(server_with(sandbox, base), raise_exceptions=True) as client:
            await call(client)
            await call(client, test_code=TEST.replace("== 0", "is None"))
            await call(client, head_sha="b" * 40)

        assert sandbox.prepared == [("owner/name", SHA), ("owner/name", "b" * 40)]
        assert len(sandbox.runs) == 3  # but every check gets its own run

    async def test_test_containers_are_limited(self, base):
        sandbox = FakeSandbox(gated=True)
        async with Client(server_with(sandbox, base), raise_exceptions=True) as client:
            calls = [asyncio.create_task(call(client)) for _ in range(MAX_TEST_CONTAINERS + 2)]
            async with asyncio.timeout(2):
                while sandbox.running < MAX_TEST_CONTAINERS:
                    await asyncio.sleep(0.005)
            for _ in range(20):
                await asyncio.sleep(0)
            assert sandbox.running == MAX_TEST_CONTAINERS  # the others wait for a slot

            sandbox.gate.set()
            results = await asyncio.gather(*calls)

        assert all(not result.is_error for result in results)
        assert sandbox.most_running == MAX_TEST_CONTAINERS
        assert len(sandbox.runs) == MAX_TEST_CONTAINERS + 2

    @pytest.mark.parametrize(
        ("test_code", "message"),
        [
            ("def test_x(:\n    pass\n", "does not compile"),
            ("   \n", "empty"),
            ("x = 1\x00\n", "does not compile"),
        ],
    )
    async def test_broken_test_is_sent_back_to_the_model(self, base, test_code, message):
        # The model wrote it, so it can fix it: a ToolError, and nothing is prepared or run.
        sandbox = FakeSandbox()
        async with Client(server_with(sandbox, base), raise_exceptions=True) as client:
            result = await call(client, test_code=test_code)
        assert result.is_error
        assert message in text_of(result)
        assert sandbox.prepared == [] and sandbox.runs == []

    @pytest.mark.parametrize(
        "arguments",
        [
            {"repo": "../x"},
            {"head_sha": "main"},
            {"head_sha": SHA.upper()},
            {"test_code": ""},
            {"test_code": "x" * 70_000},
        ],
    )
    async def test_invalid_arguments_never_reach_the_sandbox(self, base, arguments):
        sandbox = FakeSandbox()
        async with Client(server_with(sandbox, base), raise_exceptions=True) as client:
            result = await call(client, **arguments)
        assert result.is_error
        assert sandbox.prepared == [] and sandbox.runs == []

    async def test_commit_that_cant_be_prepared_is_an_error_result(self, base):
        # Not the model's fault: a normal result with status "error", and the
        # failure is remembered, so the second check doesn't prepare again.
        sandbox = FakeSandbox(prepare_failures=[ResponseTooLargeError("tarball is 60000000 bytes, over the cap")])
        async with Client(server_with(sandbox, base), raise_exceptions=True) as client:
            results = [await call(client) for _ in range(2)]

        for result in results:
            assert not result.is_error
            check = CheckResult.model_validate(result.structured_content)
            assert check.status == "error"
            assert "sandbox unavailable" in check.output_tail and "60000000 bytes" in check.output_tail
        assert len(sandbox.prepared) == 1
        assert sandbox.runs == []

    @pytest.mark.parametrize("failing_step", ["prepare", "run"])
    async def test_sandbox_trouble_is_an_error_result_and_retried(self, base, failing_step):
        trouble = SandboxError("cannot connect to the docker daemon")
        sandbox = (
            FakeSandbox(prepare_failures=[trouble, None]) if failing_step == "prepare" else FakeSandbox(run_failures=[trouble, None])
        )
        async with Client(server_with(sandbox, base), raise_exceptions=True) as client:
            first = await call(client)
            second = await call(client)

        assert CheckResult.model_validate(first.structured_content).status == "error"
        assert "docker daemon" in CheckResult.model_validate(first.structured_content).output_tail
        assert CheckResult.model_validate(second.structured_content) == CONFIRMED


@pytest.mark.docker
@pytest.mark.skipif(not e2e_ready(), reason=E2E_SKIP_REASON)
@pytest.mark.anyio
class TestRunCheckToolEndToEnd:
    """End to end through MCP: real GitHub download, real install and test containers."""

    async def test_off_by_one_is_confirmed_and_the_workspace_reused(self, base):
        server = create_server(
            lambda: GitHubClient(real_github_token() or ""), work_base=base, sweep_containers=lambda: 0
        )
        confirm = textwrap.dedent(
            """
            from stats import moving_average

            def test_includes_the_last_window():
                assert moving_average([1.0, 2.0, 3.0, 4.0], 2) == [1.5, 2.5, 3.5]
            """
        )
        reject = "from stats import median\n\ndef test_median():\n    assert median([3, 1, 2]) == 2\n"
        async with Client(server, raise_exceptions=True) as client:
            arguments = {"repo": E2E_REPO, "head_sha": E2E_HEAD_SHA}
            first = await client.call_tool("run_check", {**arguments, "test_code": confirm})
            second = await client.call_tool("run_check", {**arguments, "test_code": reject})

        confirmed = CheckResult.model_validate(first.structured_content)
        assert confirmed.status == "failed", confirmed.output_tail
        assert confirmed.failures[0].message.startswith("assert [1.5, 2.5] == [1.5, 2.5, 3.5]")
        rejected = CheckResult.model_validate(second.structured_content)
        assert rejected.status == "passed", rejected.output_tail
        assert not base.exists() or not any(base.glob("server-*"))  # removed at shutdown
