"""The long-lived MCP server over HTTP: the bearer secret, Host checks, and the host's connection."""

import asyncio
import socket
import threading
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import uvicorn
from starlette.testclient import TestClient

from reviewer.agent.mcp_host import ServerToolError, open_review_server
from reviewer.agent.nodes import ReviewError
from reviewer.github import GitHubClient
from reviewer.mcp_server.server import BearerTokenMiddleware, build_app, create_server

TOKEN = "test-server-token-0123456789abcdef-xyz"
INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
}
MCP_HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json"}


def no_github(request: httpx.Request) -> httpx.Response:
    return httpx.Response(404, json={"message": "Not Found"})


def make_app(tmp_path: Path):
    mcp = create_server(
        lambda: GitHubClient("test-token", transport=httpx.MockTransport(no_github), max_attempts=1),
        work_base=tmp_path / "base",
        sweep_containers=lambda: 0,
    )
    return build_app(mcp, token=TOKEN, host="127.0.0.1")


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(make_app(tmp_path), base_url="http://127.0.0.1:8100") as test_client:
        yield test_client


class TestBearerSecret:
    def test_no_token_is_refused(self, client: TestClient) -> None:
        response = client.post("/mcp", json=INITIALIZE, headers=MCP_HEADERS)
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"

    @pytest.mark.parametrize("value", [f"Bearer {TOKEN[:-1]}", f"Bearer {TOKEN}x", TOKEN, f"Basic {TOKEN}", "Bearer "])
    def test_wrong_tokens_are_refused(self, client: TestClient, value: str) -> None:
        response = client.post("/mcp", json=INITIALIZE, headers=MCP_HEADERS | {"authorization": value})
        assert response.status_code == 401

    def test_the_right_token_reaches_the_mcp_endpoint(self, client: TestClient) -> None:
        response = client.post("/mcp", json=INITIALIZE, headers=MCP_HEADERS | {"authorization": f"Bearer {TOKEN}"})
        assert response.status_code == 200

    def test_every_path_needs_the_token(self, client: TestClient) -> None:
        assert client.get("/anything").status_code == 401

    def test_short_tokens_are_refused_at_startup(self) -> None:
        with pytest.raises(ValueError):
            BearerTokenMiddleware(lambda scope, receive, send: None, "short")  # type: ignore[arg-type]


class TestHostChecks:
    """DNS rebinding: a web page at evil.example resolving to 127.0.0.1 sends its own Host/Origin."""

    def test_a_foreign_host_header_is_refused_even_with_the_token(self, client: TestClient) -> None:
        headers = MCP_HEADERS | {"authorization": f"Bearer {TOKEN}", "host": "evil.example:8100"}
        assert client.post("/mcp", json=INITIALIZE, headers=headers).status_code in (400, 421)

    def test_a_foreign_origin_is_refused_even_with_the_token(self, client: TestClient) -> None:
        headers = MCP_HEADERS | {"authorization": f"Bearer {TOKEN}", "origin": "http://evil.example"}
        assert client.post("/mcp", json=INITIALIZE, headers=headers).status_code in (400, 403)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def live_url(tmp_path: Path) -> Iterator[str]:
    """The real server on a free localhost port, in a thread."""
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(make_app(tmp_path), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        if not thread.is_alive():
            raise RuntimeError("the test server did not start")
        threading.Event().wait(0.01)
    yield f"http://127.0.0.1:{port}/mcp"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.mark.anyio
class TestHostConnection:
    async def test_connects_with_the_token_and_lists_the_tools(self, live_url: str) -> None:
        async with open_review_server(live_url, TOKEN) as server:
            names = set(await server._listed_tools())  # pyright: ignore[reportPrivateUsage]
        assert {"get_pr_diff", "get_file_content", "run_check", "find_repo_docs", "post_review", "get_compare_diff"} <= names

    async def test_a_wrong_token_is_a_server_tool_error(self, live_url: str) -> None:
        with pytest.raises(ServerToolError, match="MCP_SERVER_TOKEN"):
            async with open_review_server(live_url, "x" * 40):
                pass

    async def test_a_server_that_is_not_running_is_a_server_tool_error(self) -> None:
        with pytest.raises(ServerToolError, match="not reachable"):
            async with open_review_server(f"http://127.0.0.1:{free_port()}/mcp", TOKEN):
                pass

    async def test_errors_from_the_review_come_out_unwrapped(self, live_url: str) -> None:
        # The SDK wraps errors raised inside the connection in exception groups;
        # the webhook's `except ReviewError` must still match.
        with pytest.raises(ReviewError):
            async with open_review_server(live_url, TOKEN):
                raise ReviewError("model failed", 429)

    async def test_several_errors_stay_grouped(self, live_url: str) -> None:
        async def fail(message: str) -> None:
            raise ValueError(message)

        with pytest.raises(ExceptionGroup):
            async with open_review_server(live_url, TOKEN):
                async with asyncio.TaskGroup() as group:
                    group.create_task(fail("a"))
                    group.create_task(fail("b"))
