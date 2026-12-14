"""`GitHubClient`: the GitHub REST API calls the reviewer makes.

One shared `httpx.AsyncClient` per GitHubClient; use it as `async with GitHubClient(token) as gh:`.
Every call goes through `_request`, which retries what is safe to retry (see
retry.py), except `download_tarball`, which streams.

Sections: sending requests · pull requests · repository contents · comments.
"""

import asyncio
import base64
import logging
import random
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx

from reviewer.github.errors import (
    FileNotFoundInRepoError,
    FileTooLargeError,
    GitHubAPIError,
    NotAFileError,
    ResponseTooLargeError,
    api_error,
)
from reviewer.github.retry import is_secondary_rate_limit, retry_delay, should_retry
from reviewer.github.validation import is_valid_repo, is_valid_repo_path, is_valid_sha

logger = logging.getLogger(__name__)

ACCEPT_JSON = {"Accept": "application/vnd.github+json"}
ACCEPT_DIFF = {"Accept": "application/vnd.github.diff"}
ACCEPT_SHA = {"Accept": "application/vnd.github.sha"}

# Hidden marker (invisible once GitHub renders the Markdown) that identifies the
# bot's review comment, so a later push updates it instead of adding another.
COMMENT_MARKER = "<!-- pr-reviewer -->"
# A review's body starts with REVIEW_MARKER + head sha + " -->"; each inline comment
# ends with "<!-- pr-reviewer:finding N -->", N its index in the posted review.
REVIEW_MARKER = "<!-- pr-reviewer:review "
_FINDING_MARKER = re.compile(r"<!-- pr-reviewer:finding (\d+) -->")


@dataclass(frozen=True, slots=True)
class ReviewCommentDraft:
    """One inline comment to post: on `line` of the new version of `path`."""

    path: str
    line: int
    body: str


@dataclass(frozen=True, slots=True)
class Comparison:
    """GitHub's compare of base...head."""

    status: str  # "ahead" (head builds on base), "identical", "behind" or "diverged" (history rewritten)
    includes_merge: bool  # a commit after base merges another branch in (e.g. main)
    diff: str


@dataclass(frozen=True, slots=True)
class PostedReview:
    id: int
    html_url: str
    comment_ids: list[int | None]  # per draft, in order; None if GitHub didn't return it


def _comment_marker(index: int) -> str:
    return f"<!-- pr-reviewer:finding {index} -->"


def _marker_index(body: str) -> int | None:
    match = _FINDING_MARKER.search(body)
    return int(match.group(1)) if match else None

# Upper bound on comment pages to scan (100 comments each) when looking for the
# bot's own comment, so a huge thread can't keep the task paging forever.
MAX_COMMENT_PAGES = 10


class GitHubClient:
    def __init__(
        self,
        token: str,
        *,
        base_url: str = "https://api.github.com",
        timeout: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
        max_attempts: int = 4,
        base_delay: float = 1.0,
        max_delay: float = 30.0,
        max_wait: float = 60.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.time,
        rng: random.Random | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.max_wait = max_wait
        self._sleep = sleep
        self._clock = clock
        self._rng = rng or random.Random()
        self._login: str | None = None  # the token's own login, fetched once

        self._client = httpx.AsyncClient(
            base_url=base_url,
            transport=transport,
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )

    async def __aenter__(self) -> "GitHubClient":
        return self

    async def __aexit__(self, exc_type, exc_value, exc_tb) -> None:
        await self._client.aclose()

    # ------------------------------------------------------------------
    # Sending requests (retries and waiting)
    # ------------------------------------------------------------------

    def _backoff(self, attempt: int) -> float:
        """Full jitter: uniform(0, min(max_delay, base_delay * 2^(attempt-1)))."""
        ceiling = min(self.max_delay, self.base_delay * (2 ** (attempt - 1)))
        return self._rng.uniform(0.0, ceiling)

    def _compute_delay(self, response: httpx.Response | None, attempt: int) -> float:
        if response is not None:
            header_delay = retry_delay(response, self._clock())
            if header_delay is not None:
                # Clock skew can make reset - now negative.
                return max(0.0, header_delay)

            if is_secondary_rate_limit(response):
                # GitHub: wait at least a minute, then back off exponentially.
                secondary_ceiling = max(60.0, 60.0 * (2 ** (attempt - 1)))
                return self._rng.uniform(60.0, secondary_ceiling)

        return max(0.0, self._backoff(attempt))

    async def _request(self, method: str, url: str, **kwargs) -> httpx.Response:
        for attempt in range(1, self.max_attempts + 1):
            response: httpx.Response | None = None
            error: httpx.RequestError | None = None

            try:
                response = await self._client.request(method=method, url=url, **kwargs)
            except httpx.RequestError as err:
                error = err

            if response is not None and response.is_success:
                return response

            status_label = response.status_code if response is not None else type(error).__name__

            if not should_retry(method, response=response, error=error) or attempt == self.max_attempts:
                logger.error("GitHub API failed %s %s: status=%s", method, url, status_label)
                raise api_error(response, error) from error

            delay = self._compute_delay(response, attempt)
            if delay > self.max_wait:
                # e.g. the rate limit resets in 40 minutes: don't hold a background
                # task that long. Fail now; a later redelivery can try again.
                logger.error(
                    "GitHub API failed %s %s: status=%s, wait %.1fs exceeds max_wait %.1fs",
                    method, url, status_label, delay, self.max_wait,
                )
                raise api_error(response, error) from error

            logger.warning(
                "GitHub %s %s: status=%s, retrying in %.1fs (attempt %d/%d)",
                method, url, status_label, delay, attempt, self.max_attempts,
            )
            await self._sleep(delay)

        raise AssertionError("unreachable: the loop returns or raises")

    # ------------------------------------------------------------------
    # Pull requests
    # ------------------------------------------------------------------

    async def get_pr_diff(self, repo: str, number: int) -> str:
        response = await self._request("GET", f"/repos/{repo}/pulls/{number}", headers=ACCEPT_DIFF)
        return response.text

    # ------------------------------------------------------------------
    # Repository contents (at one commit)
    # ------------------------------------------------------------------

    async def download_tarball(self, repo: str, sha: str, *, max_bytes: int) -> bytes:
        """The repo's source at `sha` as a .tar.gz, refusing anything over `max_bytes`.

        GitHub answers with a 302 to codeload.github.com, so redirects are followed
        for this call only. httpx drops the Authorization header on a redirect to
        another host, so the token never reaches codeload.

        The body is STREAMED and counted, not read in one go: a huge archive is
        abandoned as soon as it crosses the cap instead of being held in memory
        first. A lying or missing Content-Length doesn't help: the count is of
        the bytes actually received.

        One attempt, no retries (a stream can't be replayed by `_request`); the
        caller's task-level retry covers transient failures.
        Raises ResponseTooLargeError over the cap, GitHubAPIError otherwise.
        """
        url = f"/repos/{repo}/tarball/{sha}"
        chunks: list[bytes] = []
        received = 0
        try:
            async with self._client.stream("GET", url, headers=ACCEPT_JSON, follow_redirects=True) as response:
                if not response.is_success:
                    await response.aread()  # small error body, needed for .text
                    logger.error("GitHub API failed GET %s: status=%s", url, response.status_code)
                    raise api_error(response, None)

                declared = response.headers.get("content-length")
                if declared is not None and declared.isdigit() and int(declared) > max_bytes:
                    raise ResponseTooLargeError(f"tarball is {declared} bytes, over the {max_bytes}-byte cap")

                async for chunk in response.aiter_bytes():
                    received += len(chunk)
                    if received > max_bytes:
                        raise ResponseTooLargeError(f"tarball passed the {max_bytes}-byte cap while downloading")
                    chunks.append(chunk)
        except httpx.RequestError as err:
            logger.error("GitHub API failed GET %s: %s", url, type(err).__name__)
            raise api_error(None, err) from err

        logger.info("Downloaded %s@%s tarball: %d bytes", repo, sha[:7], received)
        return b"".join(chunks)

    async def get_file(self, repo: str, sha: str, path: str, *, max_bytes: int) -> bytes:
        """The bytes of the file at `path` in `repo` at commit `sha`.

        `path` is percent-encoded so "?" or "#" in a file name can't end the path
        and add or override query parameters such as `ref`.

        Raises ValueError for a bad repo, sha or path (nothing is sent);
        FileNotFoundInRepoError, NotAFileError, FileTooLargeError, or
        GitHubAPIError for anything else.
        """
        if not is_valid_repo(repo):
            raise ValueError(f"not an owner/name repo: {repo!r}")
        if not is_valid_sha(sha):
            raise ValueError(f"not a full 40-character commit sha: {sha!r}")
        if not is_valid_repo_path(path):
            raise ValueError(f"not a relative path inside the repository: {path!r}")

        try:
            response = await self._request(
                "GET", f"/repos/{repo}/contents/{quote(path, safe='/')}", params={"ref": sha}, headers=ACCEPT_JSON
            )
        except GitHubAPIError as err:
            if err.status_code == 404:
                raise FileNotFoundInRepoError(f"{path} does not exist at {sha[:7]}", 404) from err
            raise

        try:
            data = response.json()
        except ValueError as err:
            raise GitHubAPIError(f"contents of {path}: response is not JSON") from err
        return _file_bytes(data, path, max_bytes=max_bytes)

    async def get_default_branch_sha(self, repo: str) -> str:
        """The commit sha at the head of `repo`'s default branch.

        Two requests: the repository (for the branch name), then that branch's
        head commit with the `sha` media type, which answers the bare sha as text.
        Raises ValueError for a bad repo name (nothing is sent), GitHubAPIError otherwise.
        """
        if not is_valid_repo(repo):
            raise ValueError(f"not an owner/name repo: {repo!r}")

        response = await self._request("GET", f"/repos/{repo}", headers=ACCEPT_JSON)
        try:
            branch = response.json()["default_branch"]
        except (ValueError, KeyError, TypeError) as err:
            raise GitHubAPIError(f"repository {repo}: no default_branch in the response") from err
        if not isinstance(branch, str) or not branch:
            raise GitHubAPIError(f"repository {repo}: default_branch is not a branch name")

        response = await self._request("GET", f"/repos/{repo}/commits/{quote(branch, safe='/')}", headers=ACCEPT_SHA)
        sha = response.text.strip()
        if not is_valid_sha(sha):
            raise GitHubAPIError(f"head of {repo}@{branch}: not a commit sha")
        return sha

    # ------------------------------------------------------------------
    # Reviews (inline comments live in the pulls API)
    # ------------------------------------------------------------------

    async def compare(self, repo: str, base: str, head: str) -> Comparison:
        """How `head` relates to `base`, and what the commits after `base` changed.

        A 404 (base no longer exists, e.g. after a force-push and garbage
        collection) raises GitHubAPIError. `includes_merge` is also True when
        there are more commits than one page lists, so a merge can't be missed.
        """
        url = f"/repos/{repo}/compare/{base}...{head}"
        info = (await self._request("GET", url, headers=ACCEPT_JSON, params={"per_page": 100})).json()
        commits = info.get("commits") or []
        includes_merge = int(info.get("total_commits", len(commits))) > len(commits) or any(
            len(commit.get("parents") or []) > 1 for commit in commits
        )
        diff = await self._request("GET", url, headers=ACCEPT_DIFF)
        return Comparison(status=str(info.get("status", "")), includes_merge=includes_merge, diff=diff.text)

    async def create_review(
        self, repo: str, number: int, *, commit_id: str, body: str, comments: list[ReviewCommentDraft]
    ) -> PostedReview:
        """Post a review (event COMMENT) with inline comments on `commit_id`, unless the bot already did.

        GitHub refuses the whole review (422) if one comment's line isn't in the
        diff, so callers validate first. A POST that timed out may still have
        worked: the bot's reviews on this commit are listed first, so a retry
        finds the earlier one instead of posting twice. A review counts as ours
        only if the token's own login wrote it and its body has the marker.
        Each comment's body gets a hidden marker with its index, which is how
        the posted comment ids are matched back to `comments`.
        """
        marked_body = f"{REVIEW_MARKER}{commit_id} -->\n{body}"
        existing = await self._find_review(repo, number, commit_id)
        if existing is None:
            response = await self._request(
                "POST",
                f"/repos/{repo}/pulls/{number}/reviews",
                headers=ACCEPT_JSON,
                json={
                    "commit_id": commit_id,
                    "body": marked_body,
                    "event": "COMMENT",
                    "comments": [
                        {"path": c.path, "line": c.line, "side": "RIGHT", "body": f"{c.body}\n{_comment_marker(i)}"}
                        for i, c in enumerate(comments)
                    ],
                },
            )
            existing = response.json()
        review_id = int(existing["id"])
        posted = await self._review_comments(repo, number, review_id)
        comment_ids: list[int | None] = [None] * len(comments)
        for comment in posted:
            index = _marker_index(comment.get("body") or "")
            if index is not None and 0 <= index < len(comments):
                comment_ids[index] = int(comment["id"])
        return PostedReview(id=review_id, html_url=str(existing.get("html_url", "")), comment_ids=comment_ids)

    async def reply_to_review_comment(self, repo: str, number: int, comment_id: int, body: str) -> str:
        response = await self._request(
            "POST",
            f"/repos/{repo}/pulls/{number}/comments/{comment_id}/replies",
            headers=ACCEPT_JSON,
            json={"body": body},
        )
        return response.json()["html_url"]

    async def _find_review(self, repo: str, number: int, commit_id: str) -> dict | None:
        login = await self._get_login()
        marker = f"{REVIEW_MARKER}{commit_id} -->"
        for review in await self._list_pages(f"/repos/{repo}/pulls/{number}/reviews?per_page=100"):
            author = (review.get("user") or {}).get("login")
            if author == login and marker in (review.get("body") or ""):
                return review
        return None

    async def _review_comments(self, repo: str, number: int, review_id: int) -> list[dict]:
        return await self._list_pages(f"/repos/{repo}/pulls/{number}/reviews/{review_id}/comments?per_page=100")

    async def _list_pages(self, first_url: str) -> list[dict]:
        items: list[dict] = []
        url: str | None = first_url
        for _ in range(MAX_COMMENT_PAGES):
            if url is None:
                break
            response = await self._request("GET", url, headers=ACCEPT_JSON)
            items.extend(response.json())
            next_link = response.links.get("next")
            url = next_link["url"] if next_link else None
        else:
            if url is not None:
                logger.warning("stopped listing %s after %d pages", first_url, MAX_COMMENT_PAGES)
        return items

    # ------------------------------------------------------------------
    # Comments (a PR's conversation comments live in the issues API)
    # ------------------------------------------------------------------

    async def post_comment(self, repo: str, number: int, body: str) -> str:
        response = await self._request(
            "POST", f"/repos/{repo}/issues/{number}/comments", headers=ACCEPT_JSON, json={"body": body}
        )
        return response.json()["html_url"]

    async def upsert_comment(self, repo: str, number: int, body: str) -> str:
        """Update the bot's review comment on the PR, or create it if there isn't one.

        Safe to repeat after a timeout: if a "lost" POST actually succeeded, the
        listing finds that comment and it gets updated, not duplicated.
        A comment counts as ours only if it has the marker AND was written by the
        token's own login: anyone can type the (invisible) marker.
        """
        marked_body = body if COMMENT_MARKER in body else f"{COMMENT_MARKER}\n{body}"
        login = await self._get_login()

        for comment in await self._list_comments(repo, number):
            author = (comment.get("user") or {}).get("login")
            if author == login and COMMENT_MARKER in (comment.get("body") or ""):
                return await self._update_comment(repo, comment["id"], marked_body)

        return await self.post_comment(repo, number, marked_body)

    async def _get_login(self) -> str:
        """The login the token acts as (with a PAT, that's you; with an App, `name[bot]`)."""
        if self._login is None:
            response = await self._request("GET", "/user", headers=ACCEPT_JSON)
            login: str = response.json()["login"]
            self._login = login
            return login
        return self._login

    async def _list_comments(self, repo: str, number: int) -> list[dict]:
        comments: list[dict] = []
        url: str | None = f"/repos/{repo}/issues/{number}/comments?per_page=100"
        pages = 0

        while url is not None:
            if pages == MAX_COMMENT_PAGES:
                logger.warning("%s#%s: stopped listing comments after %d pages", repo, number, pages)
                break
            response = await self._request("GET", url, headers=ACCEPT_JSON)
            comments.extend(response.json())
            pages += 1
            next_link = response.links.get("next")
            url = next_link["url"] if next_link else None

        return comments

    async def _update_comment(self, repo: str, comment_id: int, body: str) -> str:
        response = await self._request(
            "PATCH", f"/repos/{repo}/issues/comments/{comment_id}", headers=ACCEPT_JSON, json={"body": body}
        )
        return response.json()["html_url"]


def _file_bytes(data: Any, path: str, *, max_bytes: int) -> bytes:
    """The file's bytes from a contents-API JSON answer, or the reason there are none.

    The JSON form (not the raw media type) says what the path is, so a
    directory, submodule or symlink is refused instead of being returned as if
    it were the file. A symlink to a file inside the same repository is resolved
    by GitHub and arrives as that file.

    The size is checked before decoding: over 1 MB GitHub sends no content at
    all, so `size` is the only reliable signal, and there's no point building a
    copy that will be thrown away.
    """
    if isinstance(data, list):
        raise NotAFileError(f"{path} is a directory")
    if not isinstance(data, dict):
        raise GitHubAPIError(f"contents of {path}: unexpected response")
    kind = data.get("type")
    if kind != "file":
        raise NotAFileError(f"{path} is a {kind}, not a file")

    size = data.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise GitHubAPIError(f"contents of {path}: missing size")
    if size > max_bytes:
        raise FileTooLargeError(f"{path} is {size} bytes, over the {max_bytes}-byte cap")

    content = data.get("content")
    if data.get("encoding") != "base64" or not isinstance(content, str):
        raise GitHubAPIError(f"contents of {path}: no base64 content")
    try:
        # GitHub wraps the base64 in newlines; non-validating decoding skips them.
        raw = base64.b64decode(content)
    except ValueError as err:  # binascii.Error, or non-ASCII text
        raise GitHubAPIError(f"contents of {path}: invalid base64") from err
    if len(raw) != size:
        raise GitHubAPIError(f"contents of {path}: {len(raw)} bytes decoded, {size} expected")
    return raw
