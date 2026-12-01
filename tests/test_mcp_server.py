"""The MCP server, called through an in-memory client (no subprocess, no network).

Client(server) connects to the server object directly; the lifespan runs as in
production, with a GitHub client on a fake transport, a temporary working
directory, and no Docker.
"""

from pathlib import Path

import httpx
import pytest

from mcp import Client
from mcp.server.mcpserver import Context
from reviewer.ingest.github_client import GitHubClient
from reviewer.mcp_server.server import AppContext, create_server
from reviewer.sandbox.data_models import SandboxError
from reviewer.sandbox.work_dir import LOCK_FILE

DIFF = "diff --git a/stats.py b/stats.py\n+def mean(xs):\n"


def fake_github(handler, requests: list[httpx.Request]):
    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    return lambda: GitHubClient("test-token", transport=httpx.MockTransport(record), max_attempts=1)


@pytest.fixture
def requests() -> list[httpx.Request]:
    return []


def make_server(handler, requests: list[httpx.Request], base: Path, sweeps: list[str] | None = None):
    def sweep_containers() -> int:
        if sweeps is not None:
            sweeps.append("containers")
        return 0

    return create_server(fake_github(handler, requests), work_base=base, sweep_containers=sweep_containers)


@pytest.fixture
def base(tmp_path) -> Path:
    return tmp_path / "base"


@pytest.fixture
def server(requests, base):
    return make_server(lambda _request: httpx.Response(200, text=DIFF), requests, base)


@pytest.mark.anyio
class TestGetPRDiff:
    async def test_schema_shows_only_the_tool_arguments(self, server):
        async with Client(server, raise_exceptions=True) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        schema = tools["get_pr_diff"].input_schema
        assert set(schema["properties"]) == {"repo", "pr_number"}  # ctx is not visible to the model
        assert set(schema["required"]) == {"repo", "pr_number"}
        assert tools["get_pr_diff"].output_schema is None  # the diff is sent once, as text

    async def test_returns_the_diff(self, server, requests):
        async with Client(server, raise_exceptions=True) as client:
            result = await client.call_tool("get_pr_diff", {"repo": "owner/name", "pr_number": 1})
        assert not result.is_error
        assert result.content[0].text == DIFF  # type: ignore[union-attr]
        assert result.structured_content is None
        assert requests[0].url.path == "/repos/owner/name/pulls/1"
        assert requests[0].headers["accept"] == "application/vnd.github.diff"

    @pytest.mark.parametrize(
        "arguments",
        [
            {"repo": "../x", "pr_number": 1},  # httpx would turn /repos/../x/pulls/1 into /x/pulls/1
            {"repo": "../../user", "pr_number": 1},
            {"repo": "owner/name/pulls", "pr_number": 1},
            {"repo": "owner/name", "pr_number": 0},
            {"repo": "owner/name", "pr_number": "1; drop"},
            {"repo": "owner/name"},  # missing argument
        ],
    )
    async def test_invalid_arguments_never_reach_github(self, server, requests, arguments):
        async with Client(server, raise_exceptions=True) as client:
            result = await client.call_tool("get_pr_diff", arguments)
        assert result.is_error
        assert requests == []

    async def test_github_error_is_shown_to_the_model(self, requests, base):
        server = make_server(lambda _request: httpx.Response(404, json={"message": "Not Found"}), requests, base)
        async with Client(server, raise_exceptions=True) as client:
            result = await client.call_tool("get_pr_diff", {"repo": "owner/name", "pr_number": 99})
        assert result.is_error
        assert "could not fetch the diff of owner/name#99" in result.content[0].text  # type: ignore[union-attr]


@pytest.mark.anyio
class TestLifespan:
    async def test_startup_cleans_up_and_shutdown_removes_its_directory(self, requests, base):
        base.mkdir(mode=0o700)
        abandoned = base / "server-dead"  # a server that was killed: files left, lock not held
        (abandoned / "run-check-1").mkdir(parents=True)
        (abandoned / LOCK_FILE).touch()
        sweeps: list[str] = []
        server = make_server(lambda _request: httpx.Response(200, text=DIFF), requests, base, sweeps)

        seen: dict[str, AppContext] = {}

        @server.tool()
        async def peek(ctx: Context[AppContext]) -> str:
            seen["app"] = ctx.request_context.lifespan_context
            return "ok"

        async with Client(server, raise_exceptions=True) as client:
            await client.call_tool("peek", {})
            app = seen["app"]
            assert not abandoned.exists()
            assert sweeps == ["containers"]
            assert app.work_dir.parent == base and app.work_dir.is_dir()
            assert (app.work_dir.stat().st_mode & 0o777) == 0o700
        assert not app.work_dir.exists()

    async def test_unsafe_base_stops_the_server(self, requests, base):
        base.mkdir()
        base.chmod(0o755)  # other users could read the PR's code and the results
        server = make_server(lambda _request: httpx.Response(200, text=DIFF), requests, base)
        with pytest.raises(SandboxError, match="mode 0700"):
            async with Client(server, raise_exceptions=True):
                pass
