import base64
import json
import logging
import random
from typing import Any

import httpx
import pytest

from reviewer.github import (
    COMMENT_MARKER,
    MAX_COMMENT_PAGES,
    FileNotFoundInRepoError,
    FileTooLargeError,
    GitHubAPIError,
    GitHubClient,
    NotAFileError,
    ResponseTooLargeError,
    is_valid_repo,
    is_valid_repo_path,
    is_valid_sha,
)

TOKEN = "ghp_TEST_SECRET_123"
NOW = 1_700_000_000.0  # the fake wall clock (Unix time) every client in this file sees
MAX_ATTEMPTS = 4  # GitHubClient's default


class RecordingSleep:
    """Stand-in for `asyncio.sleep`: records each delay and returns at once.

    Retries then cost no real time, and tests can assert exactly how long the
    client *would* have waited.
    """

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


@pytest.fixture
def sleeps() -> RecordingSleep:
    return RecordingSleep()


@pytest.fixture
def make_client(sleeps):
    """Factory: `make_client(handler, **overrides)` → a GitHubClient on a MockTransport.

    Time is fake (no real sleeps, the clock is fixed at NOW) and the jitter is
    seeded, so every run is identical and instant.
    """
    def _factory(handler, **overrides):
        options: dict[str, Any] = dict(sleep=sleeps, clock=lambda: NOW, rng=random.Random(0))
        options.update(overrides)
        return GitHubClient(TOKEN, transport=httpx.MockTransport(handler), **options)
    return _factory


def scripted(*steps):
    """A handler that answers each request with the next step, in order.

    A step is an `httpx.Response` to return or an exception to raise. Returns
    `(handler, requests)`; `requests` records every attempt the client made.
    """
    queue = list(steps)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        step = queue.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    return handler, requests


@pytest.mark.anyio
async def test_get_pr_diff_request_shape(make_client):
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, text="diff --git a/x b/x\n+hello")

    async with make_client(handler) as gh:
        result = await gh.get_pr_diff("o/r", 1)

    assert result == "diff --git a/x b/x\n+hello"
    req = captured[0]
    assert req.method == "GET"
    assert req.url.path == "/repos/o/r/pulls/1"
    assert req.headers["Accept"] == "application/vnd.github.diff"
    assert req.headers["Authorization"] == f"Bearer {TOKEN}"
    assert req.headers["X-GitHub-Api-Version"] == "2022-11-28"


@pytest.mark.anyio
async def test_post_comment_request_shape(make_client):
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(201, json={"html_url": "https://github.com"})

    async with make_client(handler) as gh:
        url = await gh.post_comment("o/r", 1, "hi")

    assert url == "https://github.com"
    req = captured[0]
    assert req.method == "POST"
    assert req.url.path == "/repos/o/r/issues/1/comments"
    assert json.loads(req.content) == {"body": "hi"}


@pytest.mark.anyio
@pytest.mark.parametrize("status", [401, 404, 422, 500])
async def test_non_2xx_raises_github_api_error(make_client, sleeps, status):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, text="boom")

    async with make_client(handler) as gh:
        with pytest.raises(GitHubAPIError) as exc_info:
            await gh.get_pr_diff("o/r", 1)

    assert exc_info.value.status_code == status
    assert "boom" in exc_info.value.message
    # 500 may be temporary → retried until the attempts run out; the rest are permanent.
    expected_attempts = MAX_ATTEMPTS if status == 500 else 1
    assert len(requests) == expected_attempts
    assert len(sleeps.delays) == expected_attempts - 1


@pytest.mark.anyio
async def test_network_error_raises_chained_github_api_error(make_client):
    original_err = httpx.ConnectError("down")
    handler, requests = scripted(*[original_err] * MAX_ATTEMPTS)

    async with make_client(handler) as gh:
        with pytest.raises(GitHubAPIError) as exc_info:
            await gh.get_pr_diff("o/r", 1)

    assert exc_info.value.status_code is None
    assert exc_info.value.__cause__ is original_err
    assert len(requests) == MAX_ATTEMPTS  # never sent → retried every time


@pytest.mark.anyio
async def test_token_never_leaks_in_logs(make_client, caplog):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="Bad credentials")

    async with make_client(handler) as gh:
        with pytest.raises(GitHubAPIError):
            await gh.get_pr_diff("o/r", 1)

    assert TOKEN not in caplog.text


@pytest.mark.anyio
class TestRetries:
    """GET (fetching the diff) is safe to repeat, so temporary failures are retried."""

    async def test_temporary_errors_are_retried_until_success(self, make_client, sleeps):
        handler, requests = scripted(
            httpx.Response(502), httpx.Response(502), httpx.Response(200, text="the diff")
        )

        async with make_client(handler) as gh:
            assert await gh.get_pr_diff("o/r", 1) == "the diff"

        assert len(requests) == 3
        assert len(sleeps.delays) == 2

    async def test_gives_up_after_max_attempts(self, make_client, sleeps):
        handler, requests = scripted(*[httpx.Response(500, text="down")] * MAX_ATTEMPTS)

        async with make_client(handler) as gh:
            with pytest.raises(GitHubAPIError) as exc_info:
                await gh.get_pr_diff("o/r", 1)

        assert exc_info.value.status_code == 500
        assert len(requests) == MAX_ATTEMPTS
        assert len(sleeps.delays) == MAX_ATTEMPTS - 1  # no pointless sleep after the last try

    @pytest.mark.parametrize(
        "status, text",
        [
            (401, "Bad credentials"),
            (404, "Not Found"),
            (422, "Validation Failed"),
            # A 403 with no rate-limit signal = missing permission: retrying can't fix it.
            (403, "Resource not accessible by personal access token"),
        ],
    )
    async def test_permanent_errors_are_not_retried(self, make_client, sleeps, status, text):
        handler, requests = scripted(httpx.Response(status, text=text))

        async with make_client(handler) as gh:
            with pytest.raises(GitHubAPIError) as exc_info:
                await gh.get_pr_diff("o/r", 1)

        assert exc_info.value.status_code == status
        assert len(requests) == 1
        assert sleeps.delays == []

    async def test_read_timeout_on_get_is_retried(self, make_client):
        # For a GET, an unknown outcome is harmless: reading twice changes nothing.
        handler, requests = scripted(httpx.ReadTimeout("slow"), httpx.Response(200, text="the diff"))

        async with make_client(handler) as gh:
            assert await gh.get_pr_diff("o/r", 1) == "the diff"

        assert len(requests) == 2


@pytest.mark.anyio
class TestRateLimits:
    """GitHub says how long to wait (headers); the client waits exactly that, within limits."""

    async def test_retry_after_header_is_obeyed(self, make_client, sleeps):
        handler, requests = scripted(
            httpx.Response(429, headers={"retry-after": "7"}), httpx.Response(200, text="the diff")
        )

        async with make_client(handler) as gh:
            assert await gh.get_pr_diff("o/r", 1) == "the diff"

        assert sleeps.delays == [7.0]
        assert len(requests) == 2

    async def test_rate_limited_post_is_retried(self, make_client):
        # A rate limit means GitHub refused the request BEFORE doing anything,
        # so even a POST is safe to send again.
        handler, requests = scripted(
            httpx.Response(429, headers={"retry-after": "1"}),
            httpx.Response(201, json={"html_url": "https://github.com/c/1"}),
        )

        async with make_client(handler) as gh:
            assert await gh.post_comment("o/r", 1, "hi") == "https://github.com/c/1"

        assert len(requests) == 2

    async def test_waits_until_rate_limit_reset(self, make_client, sleeps):
        # X-ratelimit-reset is a Unix timestamp → wait = reset - now (the fake clock).
        handler, _ = scripted(
            httpx.Response(403, headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": str(int(NOW) + 30)}),
            httpx.Response(200, text="the diff"),
        )

        async with make_client(handler) as gh:
            await gh.get_pr_diff("o/r", 1)

        assert sleeps.delays == [30.0]

    async def test_reset_in_the_past_waits_zero(self, make_client, sleeps):
        # Clock skew: GitHub's reset can be "before" our now. Never sleep a negative time.
        handler, _ = scripted(
            httpx.Response(403, headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": str(int(NOW) - 5)}),
            httpx.Response(200, text="the diff"),
        )

        async with make_client(handler) as gh:
            await gh.get_pr_diff("o/r", 1)

        assert sleeps.delays == [0.0]

    async def test_reset_too_far_away_fails_fast(self, make_client, sleeps):
        # Don't park a background task for an hour; fail, and let a redelivery retry.
        handler, requests = scripted(
            httpx.Response(403, headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": str(int(NOW) + 3600)}),
        )

        async with make_client(handler) as gh:
            with pytest.raises(GitHubAPIError) as exc_info:
                await gh.get_pr_diff("o/r", 1)

        assert exc_info.value.status_code == 403
        assert len(requests) == 1
        assert sleeps.delays == []

    async def test_secondary_rate_limit_waits_at_least_a_minute(self, make_client, sleeps):
        # No headers, only the message: GitHub's docs say wait at least one minute.
        handler, _ = scripted(
            httpx.Response(403, json={"message": "You have exceeded a secondary rate limit."}),
            httpx.Response(200, text="the diff"),
        )

        async with make_client(handler) as gh:
            await gh.get_pr_diff("o/r", 1)

        assert sleeps.delays == [60.0]

    async def test_unparseable_retry_after_falls_back_to_backoff(self, make_client, sleeps):
        # Retry-After can be an HTTP date; we don't parse those, so use normal backoff.
        handler, _ = scripted(
            httpx.Response(429, headers={"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}),
            httpx.Response(200, text="the diff"),
        )

        async with make_client(handler) as gh:
            await gh.get_pr_diff("o/r", 1)

        assert len(sleeps.delays) == 1
        assert 0.0 <= sleeps.delays[0] <= 1.0  # attempt 1's backoff ceiling = base_delay


@pytest.mark.anyio
class TestPostSafety:
    """A POST (creating a comment) is retried ONLY when it certainly had no effect.

    Otherwise a retry could post the same review twice.
    """

    async def test_read_timeout_on_post_is_not_retried(self, make_client, sleeps):
        # GitHub may have saved the comment and only the reply was lost.
        timeout = httpx.ReadTimeout("slow")
        handler, requests = scripted(timeout, httpx.Response(201, json={"html_url": "x"}))

        async with make_client(handler) as gh:
            with pytest.raises(GitHubAPIError) as exc_info:
                await gh.post_comment("o/r", 1, "hi")

        assert len(requests) == 1
        assert sleeps.delays == []
        assert exc_info.value.__cause__ is timeout

    @pytest.mark.parametrize(
        "error",
        [httpx.ConnectError("refused"), httpx.ConnectTimeout("no route"), httpx.PoolTimeout("pool full")],
        ids=["connect-error", "connect-timeout", "pool-timeout"],
    )
    async def test_never_sent_post_is_retried(self, make_client, error):
        # The request never left this machine, so sending it again can't duplicate it.
        handler, requests = scripted(error, httpx.Response(201, json={"html_url": "https://github.com/c/1"}))

        async with make_client(handler) as gh:
            assert await gh.post_comment("o/r", 1, "hi") == "https://github.com/c/1"

        assert len(requests) == 2

    async def test_server_error_on_post_is_not_retried(self, make_client):
        # A 502 can come back AFTER GitHub processed the request.
        handler, requests = scripted(httpx.Response(502), httpx.Response(201, json={"html_url": "x"}))

        async with make_client(handler) as gh:
            with pytest.raises(GitHubAPIError) as exc_info:
                await gh.post_comment("o/r", 1, "hi")

        assert exc_info.value.status_code == 502
        assert len(requests) == 1


class TestBackoff:
    def test_full_jitter_stays_within_the_exponential_ceiling(self):
        gh = GitHubClient(TOKEN, base_delay=1.0, max_delay=30.0, rng=random.Random(42))

        for attempt in range(1, 11):
            ceiling = min(30.0, 1.0 * 2 ** (attempt - 1))
            samples = [gh._backoff(attempt) for _ in range(50)]
            assert all(0.0 <= d <= ceiling for d in samples), attempt
            # Not vacuous: the delays really are random, and really use the range.
            assert len(set(samples)) > 1
            assert max(samples) > ceiling / 2

    def test_max_attempts_below_one_is_rejected(self):
        with pytest.raises(ValueError, match="max_attempts"):
            GitHubClient(TOKEN, max_attempts=0)


@pytest.mark.anyio
async def test_each_retry_is_logged_without_the_token(make_client, caplog):
    caplog.set_level(logging.WARNING, logger="reviewer.github.client")
    handler, _ = scripted(httpx.Response(502), httpx.Response(502), httpx.Response(200, text="d"))

    async with make_client(handler) as gh:
        await gh.get_pr_diff("o/r", 1)

    assert caplog.text.count("retrying in") == 2
    assert TOKEN not in caplog.text


# ---------------------------------------------------------------- upsert_comment

BOT = "review-bot"  # the login the token acts as (GET /user)


def comment(comment_id: int, login: str, body: str) -> dict:
    """A comment in GitHub's REST shape (only the fields the client reads)."""
    return {"id": comment_id, "user": {"login": login}, "body": body}


class FakeGitHubAPI:
    """A tiny stateful GitHub: /user, list (paginated) / create / update issue comments.

    Use it as the MockTransport handler. `calls` records (method, path) for each
    request. Set `lose_next_post_reply = True` to make the next POST *succeed*
    (the comment is stored) but raise ReadTimeout.
    """

    def __init__(self, comments: list[dict] | None = None, *, per_page: int = 100) -> None:
        self.comments = list(comments or [])
        self.per_page = per_page
        self.calls: list[tuple[str, str]] = []
        self.patched: dict[int, str] = {}
        self.lose_next_post_reply = False
        self._next_id = 1000

    def __call__(self, request: httpx.Request) -> httpx.Response:
        method, path = request.method, request.url.path
        self.calls.append((method, path))

        if method == "GET" and path == "/user":
            return httpx.Response(200, json={"login": BOT})

        if method == "GET" and path.endswith("/comments"):
            page = int(request.url.params.get("page", "1"))
            start = (page - 1) * self.per_page
            headers = {}
            if start + self.per_page < len(self.comments):
                headers["link"] = f'<https://api.github.com{path}?per_page={self.per_page}&page={page + 1}>; rel="next"'
            return httpx.Response(200, json=self.comments[start:start + self.per_page], headers=headers)

        if method == "POST" and path.endswith("/comments"):
            body = json.loads(request.content)["body"]
            self.comments.append(comment(self._next_id, BOT, body))
            self._next_id += 1
            if self.lose_next_post_reply:
                self.lose_next_post_reply = False
                raise httpx.ReadTimeout("saved, but the reply was lost")
            return httpx.Response(201, json={"html_url": f"https://github.com/c/{self._next_id - 1}"})

        if method == "PATCH" and "/issues/comments/" in path:
            comment_id = int(path.rsplit("/", 1)[1])
            self.patched[comment_id] = json.loads(request.content)["body"]
            return httpx.Response(200, json={"html_url": f"https://github.com/c/{comment_id}"})

        return httpx.Response(404, text=f"unexpected {method} {path}")

    def methods(self) -> list[str]:
        return [method for method, _ in self.calls]


@pytest.mark.anyio
class TestUpsertComment:
    """One review comment per PR: found by marker AND author, updated (PATCH) or created (POST)."""

    async def test_creates_comment_with_marker_when_none_exists(self, make_client):
        api = FakeGitHubAPI()

        async with make_client(api) as gh:
            url = await gh.upsert_comment("o/r", 1, "the review")

        assert api.methods() == ["GET", "GET", "POST"]  # /user, list, create
        assert url == "https://github.com/c/1000"
        assert api.comments[0]["body"] == f"{COMMENT_MARKER}\nthe review"

    async def test_updates_own_comment_instead_of_posting(self, make_client):
        # The second push of a PR edits the existing review.
        api = FakeGitHubAPI([comment(42, BOT, f"{COMMENT_MARKER}\nold review")])

        async with make_client(api) as gh:
            url = await gh.upsert_comment("o/r", 1, "new review")

        assert ("PATCH", "/repos/o/r/issues/comments/42") in api.calls
        assert "POST" not in api.methods()
        assert api.patched[42] == f"{COMMENT_MARKER}\nnew review"
        assert url == "https://github.com/c/42"

    async def test_marker_in_someone_elses_comment_is_ignored(self, make_client):
        # Anyone can type the invisible marker; we must not edit their comment.
        api = FakeGitHubAPI([comment(7, "stranger", f"{COMMENT_MARKER}\nlol")])

        async with make_client(api) as gh:
            await gh.upsert_comment("o/r", 1, "the review")

        assert "PATCH" not in api.methods()
        assert api.methods()[-1] == "POST"

    async def test_own_comment_without_marker_is_left_alone(self, make_client):
        # With a PAT the bot IS you, so your normal comments share its login.
        api = FakeGitHubAPI([comment(7, BOT, "a normal human comment")])

        async with make_client(api) as gh:
            await gh.upsert_comment("o/r", 1, "the review")

        assert "PATCH" not in api.methods()
        assert api.methods()[-1] == "POST"

    async def test_finds_own_comment_on_a_later_page(self, make_client):
        api = FakeGitHubAPI(
            [comment(1, "a", "x"), comment(2, "b", "y"), comment(3, BOT, f"{COMMENT_MARKER}\nold")],
            per_page=2,
        )

        async with make_client(api) as gh:
            await gh.upsert_comment("o/r", 1, "new")

        list_calls = [c for c in api.calls if c[0] == "GET" and c[1].endswith("/comments")]
        assert len(list_calls) == 2
        assert 3 in api.patched

    async def test_login_is_fetched_once_per_client(self, make_client):
        api = FakeGitHubAPI()

        async with make_client(api) as gh:
            await gh.upsert_comment("o/r", 1, "first")
            await gh.upsert_comment("o/r", 1, "second")

        assert api.calls.count(("GET", "/user")) == 1

    async def test_stops_listing_after_the_page_cap(self, make_client):
        # A huge thread can't keep the task paging forever.
        many = [comment(i, "someone", "hi") for i in range(MAX_COMMENT_PAGES + 5)]
        api = FakeGitHubAPI(many, per_page=1)

        async with make_client(api) as gh:
            await gh.upsert_comment("o/r", 1, "the review")

        list_calls = [c for c in api.calls if c[0] == "GET" and c[1].endswith("/comments")]
        assert len(list_calls) == MAX_COMMENT_PAGES

    async def test_retry_after_lost_post_reply_updates_instead_of_duplicating(self, make_client):
        # The POST succeeds on GitHub but the reply
        # is lost (ReadTimeout). The client must not blindly re-POST; the next
        # upsert (a redelivery) finds the comment and PATCHes it → still ONE comment.
        api = FakeGitHubAPI()
        api.lose_next_post_reply = True

        async with make_client(api) as gh:
            with pytest.raises(GitHubAPIError):
                await gh.upsert_comment("o/r", 1, "the review")
            assert api.methods().count("POST") == 1  # not retried

            await gh.upsert_comment("o/r", 1, "the review")

        assert len(api.comments) == 1
        assert api.methods().count("POST") == 1
        assert api.methods()[-1] == "PATCH"


class TestDownloadTarball:
    """`download_tarball` follows GitHub's redirect, never leaks the token, and enforces the byte cap."""

    SHA = "1f0e9d8c7b6a5f4e3d2c1b0a9f8e7d6c5b4a3f2e"
    CODELOAD = "https://codeload.github.com/octo-org/sample-repo/legacy.tar.gz/1f0e9d8"

    def redirecting(self, final: httpx.Response):
        """GitHub's real shape: api.github.com answers 302 → codeload serves the bytes."""
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if request.url.host == "api.github.com":
                return httpx.Response(302, headers={"location": self.CODELOAD})
            return final

        return handler, requests

    @pytest.mark.anyio
    async def test_follows_the_redirect_and_returns_the_bytes(self, make_client):
        handler, requests = self.redirecting(httpx.Response(200, content=b"TARBALL"))
        async with make_client(handler) as gh:
            data = await gh.download_tarball("octo-org/sample-repo", self.SHA, max_bytes=100)

        assert data == b"TARBALL"
        assert [r.url.path for r in requests] == [
            f"/repos/octo-org/sample-repo/tarball/{self.SHA}",
            "/octo-org/sample-repo/legacy.tar.gz/1f0e9d8",
        ]

    @pytest.mark.anyio
    async def test_token_is_not_sent_to_codeload(self, make_client):
        # The token goes to api.github.com only; httpx drops it on a cross-host redirect.
        handler, requests = self.redirecting(httpx.Response(200, content=b"x"))
        async with make_client(handler) as gh:
            await gh.download_tarball("octo-org/sample-repo", self.SHA, max_bytes=100)

        api, codeload = requests
        assert api.headers["authorization"] == f"Bearer {TOKEN}"
        assert "authorization" not in codeload.headers

    @pytest.mark.anyio
    async def test_declared_size_over_the_cap_is_refused(self, make_client):
        handler, _ = self.redirecting(httpx.Response(200, content=b"x" * 101))
        async with make_client(handler) as gh:
            with pytest.raises(ResponseTooLargeError, match="101 bytes"):
                await gh.download_tarball("octo-org/sample-repo", self.SHA, max_bytes=100)

    @pytest.mark.anyio
    async def test_streamed_size_over_the_cap_is_refused(self, make_client):
        # No Content-Length (chunked), so only counting the bytes catches it.
        sent: list[int] = []

        async def endless():
            for _ in range(1000):
                sent.append(1)
                yield b"x" * 64

        handler, _ = self.redirecting(httpx.Response(200, content=endless()))
        async with make_client(handler) as gh:
            with pytest.raises(ResponseTooLargeError, match="while downloading"):
                await gh.download_tarball("octo-org/sample-repo", self.SHA, max_bytes=200)
        assert len(sent) < 10  # stopped right after the cap, not after the whole stream

    @pytest.mark.anyio
    async def test_not_found_raises_github_api_error(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(404, json={"message": "Not Found"})

        async with make_client(handler) as gh:
            with pytest.raises(GitHubAPIError) as info:
                await gh.download_tarball("octo-org/sample-repo", self.SHA, max_bytes=100)
        assert info.value.status_code == 404
        assert "Not Found" in info.value.message

    @pytest.mark.anyio
    async def test_network_error_raises_github_api_error(self, make_client):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("boom", request=request)

        async with make_client(handler) as gh:
            with pytest.raises(GitHubAPIError) as info:
                await gh.download_tarball("octo-org/sample-repo", self.SHA, max_bytes=100)
        assert isinstance(info.value.__cause__, httpx.ConnectError)


class TestIsValidRepo:
    @pytest.mark.parametrize("repo", ["octo-org/sample-repo", "a/b", "org/.github", "o/name_with.dots-1"])
    def test_valid(self, repo):
        assert is_valid_repo(repo)

    @pytest.mark.parametrize(
        "repo",
        [
            "../x",  # "/repos/../x/pulls/1" would be normalised to "/x/pulls/1"
            "owner/..",
            "owner/.",
            "./x",
            "owner",
            "owner/name/pulls",
            "owner/na me",
            "owner/name?x=1",
            "",
            "o" * 40 + "/name",  # owners are at most 39 characters
        ],
    )
    def test_invalid(self, repo):
        assert not is_valid_repo(repo)


SHA = "1f0e9d8c7b6a5f4e3d2c1b0a9f8e7d6c5b4a3f2e"


def file_json(data: bytes, *, path: str = "stats.py", **overrides: Any) -> dict:
    """The contents API's answer for a file: base64 wrapped at 60 characters, like GitHub's."""
    encoded = base64.b64encode(data).decode()
    wrapped = "\n".join(encoded[i : i + 60] for i in range(0, len(encoded), 60)) + "\n"
    body = {"type": "file", "path": path, "size": len(data), "encoding": "base64", "content": wrapped}
    body.update(overrides)
    return body


@pytest.mark.anyio
class TestGetFile:
    """`get_file` reads one file at a pinned commit and refuses anything that isn't a small regular file."""

    def answering(self, response: httpx.Response):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return response

        return handler, requests

    async def test_returns_the_decoded_bytes_at_the_commit(self, make_client):
        data = b"def mean(xs):\n    return sum(xs) / len(xs)\n" * 5  # long enough to be wrapped
        handler, requests = self.answering(httpx.Response(200, json=file_json(data)))
        async with make_client(handler) as gh:
            assert await gh.get_file("owner/name", SHA, "pkg/stats.py", max_bytes=1000) == data

        (request,) = requests
        assert request.url.path == "/repos/owner/name/contents/pkg/stats.py"
        assert request.url.params["ref"] == SHA
        assert request.headers["accept"] == "application/vnd.github+json"

    async def test_special_characters_cannot_change_the_query(self, make_client):
        # Unquoted, "?ref=main" would start the query and "#" would cut it off.
        handler, requests = self.answering(httpx.Response(200, json=file_json(b"x")))
        async with make_client(handler) as gh:
            await gh.get_file("owner/name", SHA, "a b/c?ref=main#e.py", max_bytes=10)

        (request,) = requests
        assert request.url.raw_path == f"/repos/owner/name/contents/a%20b/c%3Fref%3Dmain%23e.py?ref={SHA}".encode()
        assert request.url.params.get_list("ref") == [SHA]

    @pytest.mark.parametrize(
        ("body", "kind"),
        [
            ([{"type": "file", "name": "a.py"}], "directory"),  # a directory is a JSON list
            ({"type": "symlink", "target": "/etc/passwd", "size": 11}, "symlink"),
            ({"type": "submodule", "size": 0}, "submodule"),
        ],
    )
    async def test_anything_but_a_file_is_refused(self, make_client, body, kind):
        handler, _ = self.answering(httpx.Response(200, json=body))
        async with make_client(handler) as gh:
            with pytest.raises(NotAFileError, match=kind):
                await gh.get_file("owner/name", SHA, "thing", max_bytes=1000)

    async def test_over_the_cap_is_refused_before_decoding(self, make_client):
        # Over 1 MB GitHub sends no content at all; the size alone must decide.
        body = {"type": "file", "size": 2_000_000, "encoding": "none", "content": ""}
        handler, _ = self.answering(httpx.Response(200, json=body))
        async with make_client(handler) as gh:
            with pytest.raises(FileTooLargeError, match="2000000 bytes"):
                await gh.get_file("owner/name", SHA, "big.json", max_bytes=1000)

    async def test_missing_file_has_its_own_error(self, make_client):
        handler, _ = self.answering(httpx.Response(404, json={"message": "Not Found"}))
        async with make_client(handler) as gh:
            with pytest.raises(FileNotFoundInRepoError, match="nope.py does not exist at 1f0e9d8") as info:
                await gh.get_file("owner/name", SHA, "nope.py", max_bytes=1000)
        assert info.value.status_code == 404

    @pytest.mark.parametrize(
        "overrides",
        [
            {"size": 3},  # decodes to a different length
            {"content": "!!!not base64 at all"},
            {"content": "é"},  # non-ASCII text
            {"encoding": "none"},
            {"size": "12"},
        ],
    )
    async def test_malformed_answer_is_an_api_error(self, make_client, overrides):
        handler, _ = self.answering(httpx.Response(200, json=file_json(b"hello world", **overrides)))
        async with make_client(handler) as gh:
            with pytest.raises(GitHubAPIError, match="contents of stats.py"):
                await gh.get_file("owner/name", SHA, "stats.py", max_bytes=1000)

    @pytest.mark.parametrize(
        ("repo", "sha", "path"),
        [
            ("../x", SHA, "a.py"),
            ("owner/name", "main", "a.py"),
            ("owner/name", SHA, "../secrets"),
            ("owner/name", SHA, "/etc/passwd"),
        ],
    )
    async def test_bad_arguments_send_nothing(self, make_client, repo, sha, path):
        handler, requests = self.answering(httpx.Response(200, json=file_json(b"x")))
        async with make_client(handler) as gh:
            with pytest.raises(ValueError):
                await gh.get_file(repo, sha, path, max_bytes=1000)
        assert requests == []


class TestGetDefaultBranchSha:
    """`get_default_branch_sha` asks for the branch name, then that branch's head as a bare sha."""

    @pytest.mark.anyio
    async def test_reads_the_branch_then_its_head(self, make_client):
        handler, requests = scripted(
            httpx.Response(200, json={"default_branch": "main"}),
            httpx.Response(200, text=SHA + "\n"),
        )
        async with make_client(handler) as gh:
            assert await gh.get_default_branch_sha("owner/name") == SHA

        assert [r.url.path for r in requests] == ["/repos/owner/name", "/repos/owner/name/commits/main"]
        assert requests[1].headers["accept"] == "application/vnd.github.sha"

    @pytest.mark.anyio
    async def test_branch_names_with_special_characters_are_quoted(self, make_client):
        handler, requests = scripted(
            httpx.Response(200, json={"default_branch": "release/v1?x#y"}),
            httpx.Response(200, text=SHA),
        )
        async with make_client(handler) as gh:
            await gh.get_default_branch_sha("owner/name")

        assert requests[1].url.raw_path == b"/repos/owner/name/commits/release/v1%3Fx%23y"

    @pytest.mark.anyio
    async def test_bad_repo_sends_nothing(self, make_client):
        handler, requests = scripted()
        async with make_client(handler) as gh:
            with pytest.raises(ValueError):
                await gh.get_default_branch_sha("../etc")
        assert requests == []

    @pytest.mark.anyio
    @pytest.mark.parametrize("body", [{}, {"default_branch": ""}, {"default_branch": 3}, ["main"]])
    async def test_missing_branch_name_is_an_api_error(self, make_client, body):
        handler, requests = scripted(httpx.Response(200, json=body))
        async with make_client(handler) as gh:
            with pytest.raises(GitHubAPIError):
                await gh.get_default_branch_sha("owner/name")
        assert len(requests) == 1

    @pytest.mark.anyio
    @pytest.mark.parametrize("text", ["", "not-a-sha", SHA[:7], '{"sha": "x"}'])
    async def test_an_answer_that_is_not_a_sha_is_an_api_error(self, make_client, text):
        handler, _ = scripted(httpx.Response(200, json={"default_branch": "main"}), httpx.Response(200, text=text))
        async with make_client(handler) as gh:
            with pytest.raises(GitHubAPIError):
                await gh.get_default_branch_sha("owner/name")


class TestIsValidSha:
    def test_valid(self):
        assert is_valid_sha(SHA)

    @pytest.mark.parametrize("sha", ["main", SHA[:7], SHA[:39], SHA + "0", SHA.upper(), "g" * 40, ""])
    def test_invalid(self, sha):
        assert not is_valid_sha(sha)


class TestIsValidRepoPath:
    @pytest.mark.parametrize("path", ["stats.py", "src/app.py", ".github/workflows/ci.yml", "a b/c?d#e.py", "..foo", "x..y/z"])
    def test_valid(self, path):
        assert is_valid_repo_path(path)

    @pytest.mark.parametrize(
        "path",
        [
            "",
            "/etc/passwd",
            "../x",
            "a/../../x",
            "a/./b",
            ".",
            "a//b",
            "a/",
            "a\\b",
            "a\x00b",
            "a\nb",
            "a\x7fb",
            "a" * 1025,
        ],
    )
    def test_invalid(self, path):
        assert not is_valid_repo_path(path)
