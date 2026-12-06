"""The MCP server, called through an in-memory client (no subprocess, no network).

Client(server) connects to the server object directly; the lifespan runs as in
production, with a GitHub client on a fake transport, a temporary working
directory, and no Docker.
"""

import base64
from pathlib import Path

import httpx
import pytest

from mcp import Client
from mcp.server.mcpserver import Context
from reviewer.github import GitHubClient
from reviewer.mcp_server.context import AppContext
from reviewer.mcp_server.github_tools import MAX_FILE_BYTES
from reviewer.mcp_server.server import create_server
from reviewer.mcp_server.workspaces import WorkspaceCache, WorkspaceUnavailableError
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


SHA = "1f0e9d8c7b6a5f4e3d2c1b0a9f8e7d6c5b4a3f2e"
FIVE_LINES = b"one\ntwo\nthree\nfour\nfive\n"


def serving_file(data: bytes):
    """A contents-API handler that answers with `data` as a file."""
    body = {"type": "file", "size": len(data), "encoding": "base64", "content": base64.b64encode(data).decode()}
    return lambda _request: httpx.Response(200, json=body)


def text_of(result) -> str:
    return result.content[0].text  # type: ignore[union-attr]


@pytest.mark.anyio
class TestGetFileContent:
    async def read(self, handler, requests, base, **arguments):
        server = make_server(handler, requests, base)
        arguments = {"repo": "owner/name", "head_sha": SHA, "path": "stats.py", **arguments}
        async with Client(server, raise_exceptions=True) as client:
            return await client.call_tool("get_file_content", arguments)

    async def test_schema(self, server):
        async with Client(server, raise_exceptions=True) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        tool = tools["get_file_content"]
        assert set(tool.input_schema["properties"]) == {"repo", "head_sha", "path", "start_line", "end_line"}
        assert set(tool.input_schema["required"]) == {"repo", "head_sha", "path"}
        assert "relative to the repository root" in tool.input_schema["properties"]["path"]["description"]
        assert tool.output_schema is None  # the text is sent once

    async def test_returns_the_file_at_the_commit(self, requests, base):
        result = await self.read(serving_file(FIVE_LINES), requests, base)
        assert not result.is_error
        assert text_of(result) == FIVE_LINES.decode()
        assert requests[0].url.path == "/repos/owner/name/contents/stats.py"
        assert requests[0].url.params["ref"] == SHA

    @pytest.mark.parametrize(
        ("start", "end", "expected"),
        [
            (2, 3, "two\nthree\n"),
            (4, 99, "four\nfive\n"),  # an end past the last line is clamped
            (None, 2, "one\ntwo\n"),
            (5, None, "five\n"),
            (3, 3, "three\n"),
        ],
    )
    async def test_line_range(self, requests, base, start, end, expected):
        arguments = {key: value for key, value in (("start_line", start), ("end_line", end)) if value is not None}
        result = await self.read(serving_file(FIVE_LINES), requests, base, **arguments)
        assert text_of(result) == expected

    async def test_line_numbers_count_only_newlines(self, requests, base):
        # A form feed or U+2028 is not a line break for git, the diff, or this tool.
        data = "a\x0cb\nsecond\u2028still second\nlast".encode()
        result = await self.read(serving_file(data), requests, base, start_line=2)
        assert text_of(result) == "second\u2028still second\nlast"

    async def test_start_past_the_end_is_an_error(self, requests, base):
        result = await self.read(serving_file(FIVE_LINES), requests, base, start_line=6)
        assert result.is_error
        assert "past the end of the file (5 lines)" in text_of(result)

    async def test_start_after_end_never_reaches_github(self, requests, base):
        result = await self.read(serving_file(FIVE_LINES), requests, base, start_line=3, end_line=2)
        assert result.is_error
        assert requests == []

    @pytest.mark.parametrize(
        "arguments",
        [
            {"path": "../README.md"},
            {"path": "/etc/passwd"},
            {"path": "a//b"},
            {"path": "a\\b"},
            {"path": ""},
            {"head_sha": "main"},
            {"head_sha": SHA[:39]},
            {"head_sha": SHA.upper()},
            {"repo": "../x"},
            {"start_line": 0},
        ],
    )
    async def test_invalid_arguments_never_reach_github(self, requests, base, arguments):
        result = await self.read(serving_file(FIVE_LINES), requests, base, **arguments)
        assert result.is_error
        assert requests == []

    @pytest.mark.parametrize("data", [b"\xff\xfe\x00\x01", b"PK\x03\x04\x00\x00"])
    async def test_binary_file_is_refused(self, requests, base, data):
        result = await self.read(serving_file(data), requests, base)
        assert result.is_error
        assert "binary file" in text_of(result)

    @pytest.mark.parametrize(
        ("response", "message"),
        [
            (httpx.Response(404, json={"message": "Not Found"}), "stats.py does not exist at 1f0e9d8"),
            (httpx.Response(200, json=[{"name": "a.py"}]), "stats.py is a directory"),
            (httpx.Response(200, json={"type": "submodule", "size": 0}), "is a submodule"),
            (
                httpx.Response(200, json={"type": "file", "size": MAX_FILE_BYTES + 1, "encoding": "base64", "content": ""}),
                f"over the {MAX_FILE_BYTES}-byte cap",
            ),
            (httpx.Response(500, text="boom"), "could not fetch stats.py from owner/name@1f0e9d8"),
        ],
    )
    async def test_github_problems_are_shown_to_the_model(self, requests, base, response, message):
        result = await self.read(lambda _request: response, requests, base)
        assert result.is_error
        assert message in text_of(result)



def comment_api(requests: list[httpx.Request], existing: list[dict] | None = None):
    """GitHub's side of an upsert: who am I, the PR's comments, then POST or PATCH."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/user":
            return httpx.Response(200, json={"login": "review-bot"})
        if request.method == "GET":
            return httpx.Response(200, json=existing or [])
        return httpx.Response(201 if request.method == "POST" else 200, json={"html_url": "https://github.com/c/1"})

    return handler


@pytest.mark.anyio
class TestPostReviewComment:
    async def post(self, handler, requests, base, **arguments):
        server = make_server(handler, requests, base)
        arguments = {"repo": "owner/name", "pr_number": 7, "body": "### Review\nLooks fine.", **arguments}
        async with Client(server, raise_exceptions=True) as client:
            return await client.call_tool("post_review_comment", arguments)

    async def test_posts_the_review_and_returns_its_url(self, requests, base):
        result = await self.post(comment_api(requests), requests, base)
        assert not result.is_error
        assert result.structured_content == {"url": "https://github.com/c/1"}
        post = requests[-1]
        assert (post.method, post.url.path) == ("POST", "/repos/owner/name/issues/7/comments")
        assert "### Review" in post.read().decode()

    async def test_replaces_the_bots_previous_review(self, requests, base):
        mine = {"id": 42, "user": {"login": "review-bot"}, "body": "<!-- pr-reviewer -->\nold review"}
        result = await self.post(comment_api(requests, [mine]), requests, base)
        assert not result.is_error
        assert (requests[-1].method, requests[-1].url.path) == ("PATCH", "/repos/owner/name/issues/comments/42")

    @pytest.mark.parametrize("arguments", [{"body": ""}, {"body": "x" * 65_001}, {"repo": "../x"}, {"pr_number": 0}])
    async def test_invalid_arguments_never_reach_github(self, requests, base, arguments):
        result = await self.post(comment_api(requests), requests, base, **arguments)
        assert result.is_error
        assert requests == []

    async def test_github_error_is_reported(self, requests, base):
        result = await self.post(lambda _request: httpx.Response(403, json={"message": "Forbidden"}), requests, base)
        assert result.is_error
        assert "could not post the review on owner/name#7" in text_of(result)

    async def test_annotations_mark_reads_and_the_write(self, server):
        async with Client(server, raise_exceptions=True) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        for name in ("get_pr_diff", "get_file_content"):
            read = tools[name].annotations
            assert read is not None and read.read_only_hint is True
        write = tools["post_review_comment"].annotations
        assert write is not None
        assert (write.read_only_hint, write.destructive_hint, write.idempotent_hint) == (False, True, True)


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

    async def test_workspace_cache_lives_in_the_server_directory(self, requests, base):
        server = make_server(lambda _request: httpx.Response(200, text=DIFF), requests, base)
        seen: dict[str, AppContext] = {}

        @server.tool()
        async def peek(ctx: Context[AppContext]) -> str:
            seen["app"] = ctx.request_context.lifespan_context
            return "ok"

        async with Client(server, raise_exceptions=True) as client:
            await client.call_tool("peek", {})
            app = seen["app"]
            assert isinstance(app.workspaces, WorkspaceCache)
            assert (app.work_dir / "workspaces").is_dir()

        with pytest.raises(WorkspaceUnavailableError, match="closed"):  # closed at shutdown
            async with app.workspaces.lease("owner/name", "a" * 40):
                pass

    async def test_unsafe_base_stops_the_server(self, requests, base):
        base.mkdir()
        base.chmod(0o755)  # other users could read the PR's code and the results
        server = make_server(lambda _request: httpx.Response(200, text=DIFF), requests, base)
        with pytest.raises(SandboxError, match="mode 0700"):
            async with Client(server, raise_exceptions=True):
                pass
