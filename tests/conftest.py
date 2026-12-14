import os

# load env variables before imports
os.environ["WEBHOOK_SECRET"] = "test-webhook-secret-0123"  # >= 16 chars (config enforces it)
os.environ["GITHUB_TOKEN"] = "test-token"
os.environ["MCP_SERVER_TOKEN"] = "test-mcp-server-token-0123456789abcdef"  # >= 32 chars (config enforces it)
# Never let tests see the real Gemini key from .env: a test that forgets to patch
# the LLM then fails safely instead of spending quota and sending code to Google.
os.environ["GEMINI_API_KEY"] = "test-gemini-key"
os.environ["GEMINI_MODEL"] = "test-model"

import contextlib  # noqa: E402
import hashlib  # noqa: E402
import hmac  # noqa: E402
from collections.abc import AsyncGenerator  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from reviewer.agent import graph  # noqa: E402
from reviewer.agent.mcp_host import CheckRecord, PinnedArguments, ReviewOutcome  # noqa: E402
from reviewer.agent.memory import open_memory  # noqa: E402
from reviewer.agent.schemas import Finding, OpenFinding, ReviewResult  # noqa: E402
from reviewer.github.client import Comparison  # noqa: E402
from reviewer.ingest import webhook  # noqa: E402
from reviewer.rag.models import RepoDoc  # noqa: E402

FIXTURES_DIR = Path(__file__).parent / "fixtures"

@pytest.fixture
def webhook_secret() -> bytes:
    """The TEST webhook secret as bytes, the same value the app loaded at import.

    Set at the top of this file, before the app is imported, because
    `settings = Settings()` reads the environment only once.
    """
    return os.environ["WEBHOOK_SECRET"].encode()

@pytest.fixture
def client() -> TestClient:
    """An in-process HTTP client for the FastAPI app (no real server or network).

    TestClient runs background tasks before `post()` returns, so tests can check
    what the task did right after the call.
    """
    return TestClient(webhook.app)

# runs this fixture before every test automatically without having to pass it as an argument
@pytest.fixture(autouse=True)
def _clear_deliveries():
    """Reset the module-level dedupe store around every test (autouse).

    `PROCESSED_DELIVERIES` lives on the module and survives between tests.
    Without this reset, a delivery ID used in one test would make a later test
    see "Duplicate delivery ignored", and tests would depend on their run order.
    """
    webhook.PROCESSED_DELIVERIES.clear() # runs during set (before the test)
    yield
    webhook.PROCESSED_DELIVERIES.clear() # runs after the test 

@pytest.fixture
def load_fixture():
    """Factory fixture: returns `_load(name) -> bytes` for files in tests/fixtures/.

    `_load("ping")` and `_load("ping.json")` both work. It returns raw bytes,
    because the signature covers exact bytes; `json.loads` them yourself when you
    need values or a modified variant. The path is resolved from this file, so
    pytest works from any directory.
    """
    def _load(name: str) -> bytes:
        # appends .json to file name if it doesn't already have it 
        filename = name if name.endswith(".json") else f"{name}.json"
        return (FIXTURES_DIR / filename).read_bytes()
    return _load

@pytest.fixture
def sign(webhook_secret):
    """Factory fixture: returns `_sign(body, secret=None) -> "sha256=<hex>"`.

    It computes the `X-Hub-Signature-256` value the way GitHub does: HMAC-SHA256
    of the raw body, as lowercase hex. By default it uses the test secret, so the
    app accepts the result. Pass `secret=b"..."` to forge one the app must reject.
    This is how saved fixtures get valid signatures without the real secret.
    """
    def _sign(body: bytes, secret: bytes | None = None) -> str:
        _secret = webhook_secret if secret is None else secret  # bytes either way
        digest = hmac.new(_secret, body, hashlib.sha256).hexdigest()
        return f"sha256={digest}"
    return _sign

@pytest.fixture
def post_webhook(client, sign):
    """Factory fixture: returns `_post(event, body, ...)`, which POSTs to /webhook/github like GitHub.

    It sets `X-GitHub-Event`, `X-GitHub-Delivery` and (unless told not to)
    `X-Hub-Signature-256`, and sends `body` byte-for-byte (`content=`, not
    `json=`), so the bytes signed are the bytes sent.

        _post(event, body)                          signed with the test secret
        _post(event, body, signed=False)            no signature header
        _post(event, body, secret=b"wrong")         signed with another secret
        _post(event, body, signature="sha256=...")  this exact header (tampering tests)
        _post(event, body, delivery="d-1")          choose the delivery ID (dedupe tests)

    Returns the client's response (`.status_code`, `.json()`).
    """
    def _post(event: str, body: bytes, delivery: str = "test-delivery", signed: bool = True, secret: bytes | None = None, signature: str | None = None,):
        headers = {
            "X-GitHub-Event": event,
            "X-GitHub-Delivery": delivery,
        }
        if signature is not None:
            headers["X-Hub-Signature-256"] = signature
        elif signed:
            headers["X-Hub-Signature-256"] = sign(body, secret=secret)

        return client.post("/webhook/github", content=body, headers=headers)
    return _post

@pytest.fixture
def queued(monkeypatch) -> list:
    """Replace the background task with a recorder; returns the list of recorded calls.

    It patches `webhook.process_pull_request`, which works because the endpoint
    looks the name up on the module each time it runs (patch where it's looked
    up). Each call's args are appended as a tuple, so tests assert `queued == []`
    (nothing queued) or `queued == [(delivery, repo, number, sha)]`. monkeypatch
    undoes the patch after each test. Don't use it in dedupe tests, which need
    the real task.
    """
    calls = []
    def fake(*args):
        calls.append(args)

    monkeypatch.setattr(webhook, "process_pull_request", fake) # module level patching
    return calls


class FakeReviewServer:
    """Stand-in for the MCP connection (`ReviewServer`) in the webhook tests.

    `reviews_posted` records every `post_review` (repo, number, head_sha, body,
    comments) and `replies` every reply (repo, number, comment_id, body). How
    GitHub is called is tested in test_mcp_host.py; here only what the task asks for.
    """

    def __init__(self) -> None:
        # A real git diff (3 files, +3 / -2), because the task parses it.
        self.diff_to_return = (FIXTURES_DIR / "diffs" / "16_multi_file.diff").read_bytes().decode("utf-8")
        self.error_to_raise: Exception | None = None
        self.reviews_posted: list[tuple[str, int, str, str, list[dict]]] = []
        self.replies: list[tuple[str, int, int, str]] = []
        self.docs_to_return: list[RepoDoc] = []
        self.docs_requested: list[tuple[str, str]] = []  # (repo, diff)
        self.docs_limits: list[int | None] = []
        # base...head, or an exception to raise (e.g. the base commit is gone).
        self.compare_to_return: Comparison | Exception = Comparison("ahead", False, "")
        self.compared: list[tuple[str, str]] = []
        self.pr_diffs_fetched = 0

    async def get_pr_diff(self, repo: str, number: int) -> str:
        if self.error_to_raise is not None:
            raise self.error_to_raise
        self.pr_diffs_fetched += 1
        return self.diff_to_return

    async def get_compare_diff(self, repo: str, base_sha: str, head_sha: str) -> Comparison:
        self.compared.append((base_sha, head_sha))
        if isinstance(self.compare_to_return, Exception):
            raise self.compare_to_return
        return self.compare_to_return

    async def find_repo_docs(self, repo: str, diff: str, *, limit: int | None = None) -> list[RepoDoc]:
        self.docs_requested.append((repo, diff))
        self.docs_limits.append(limit)
        return list(self.docs_to_return)

    async def post_review(
        self, repo: str, number: int, head_sha: str, body: str, comments: list[dict]
    ) -> tuple[str, list[int | None]]:
        self.reviews_posted.append((repo, number, head_sha, body, comments))
        start = 1000 * len(self.reviews_posted)
        return f"https://github.com/{repo}/pull/{number}#pullrequestreview-1", [start + i for i in range(len(comments))]

    async def reply_to_review_comment(self, repo: str, number: int, comment_id: int, body: str) -> str:
        self.replies.append((repo, number, comment_id, body))
        return f"https://github.com/{repo}/pull/{number}#discussion_r{comment_id}"

    @property
    def bodies(self) -> list[str]:
        return [body for *_, body, _ in self.reviews_posted]


@pytest.fixture
def fake_server(monkeypatch, tmp_path) -> FakeReviewServer:
    """Replace `webhook.open_review_server`, so no test starts the MCP server or reaches GitHub.

    The review memory goes in a file of the test's own, so tests never share it.
    """
    fake = FakeReviewServer()

    @contextlib.asynccontextmanager
    async def open_fake() -> AsyncGenerator[FakeReviewServer, None]:
        yield fake

    @contextlib.asynccontextmanager
    async def open_test_memory():
        async with open_memory(tmp_path / "memory.sqlite") as saver:
            yield saver

    monkeypatch.setattr(webhook, "open_review_server", open_fake)
    monkeypatch.setattr(webhook, "open_memory", open_test_memory)
    return fake


def a_finding(**fields) -> Finding:
    """A finding on calc.py line 2 (an added line of the default fake diff), unless told otherwise."""
    defaults = dict(
        path="calc.py", line=2, severity="warning", category="bug", title="FAKE FINDING", explanation="It is wrong."
    )
    return Finding(**{**defaults, **fields})


class FakeReview:
    """Stand-in for `ReviewSession`: records what each review was given, returns canned results.

    `results_to_return` is used in order: the first for the review, the next
    ones for each correction (the last one repeats). Set `error_to_raise` to
    fail like the real one (e.g. a `ReviewError` for a Gemini rate limit), and
    `checks_to_return` for checks the "model" ran.
    """

    def __init__(self) -> None:
        self.results_to_return: list[ReviewResult] = [ReviewResult(findings=[a_finding()])]
        self.checks_to_return: list[CheckRecord] = []
        self.error_to_raise: Exception | None = None
        self.diffs_reviewed: list[str] = []
        self.pinned: list[PinnedArguments] = []
        self.docs: list[list[RepoDoc] | None] = []
        self.previous: list[list[OpenFinding]] = []
        self.corrections: list[list[str]] = []
        # Stand-in for the model choosing docs: keeps the candidates whose path is here (None = all).
        self.docs_to_pick: set[str] | None = None
        self.docs_offered: list[list[RepoDoc]] = []

    async def pick_docs(self, diff: str, candidates: list[RepoDoc]) -> list[RepoDoc]:
        self.docs_offered.append(list(candidates))
        if self.docs_to_pick is None:
            return list(candidates)
        return [c for c in candidates if c.path in self.docs_to_pick]

    def session(
        self,
        diff: str,
        *,
        pinned: PinnedArguments,
        server: object,
        docs: list[RepoDoc] | None = None,
        previous: list[OpenFinding] | None = None,
        generate_fn: object = None,
    ) -> "FakeSession":
        self.diffs_reviewed.append(diff)
        self.pinned.append(pinned)
        self.docs.append(docs)
        self.previous.append(list(previous or []))
        return FakeSession(self)


class FakeSession:
    def __init__(self, review: FakeReview) -> None:
        self._review = review
        self._answers = 0

    def _next(self) -> ReviewOutcome:
        if self._review.error_to_raise is not None:
            raise self._review.error_to_raise
        results = self._review.results_to_return
        result = results[min(self._answers, len(results) - 1)]
        self._answers += 1
        return ReviewOutcome(result, list(self._review.checks_to_return))

    async def review(self) -> ReviewOutcome:
        return self._next()

    async def correct(self, problems: list[str]) -> ReviewOutcome:
        self._review.corrections.append(list(problems))
        return self._next()


@pytest.fixture
def fake_review(monkeypatch) -> FakeReview:
    """Replace the model's side of the review (the session and the doc pick), so no test calls Gemini."""
    fake = FakeReview()
    monkeypatch.setattr(graph, "ReviewSession", fake.session)
    monkeypatch.setattr(webhook, "pick_docs", fake.pick_docs)
    return fake
