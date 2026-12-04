"""Errors raised by the GitHub client.

Every failure is a `GitHubAPIError`; a subclass marks a case a caller may want
to handle on its own.
"""

import httpx


class GitHubAPIError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        self.status_code = status_code
        self.message = message
        prefix = f"GitHub API Error ({self.status_code})" if self.status_code else "GitHub API Network Error"
        super().__init__(f"{prefix} : {message}")


class ResponseTooLargeError(GitHubAPIError):
    """A download went over its byte cap and was abandoned (nothing is returned)."""


def api_error(response: httpx.Response | None, error: httpx.RequestError | None) -> GitHubAPIError:
    """The GitHubAPIError for a failed attempt (chain it with `raise ... from error`)."""
    if error is not None:
        return GitHubAPIError(f"Request Error: {error}")
    assert response is not None
    return GitHubAPIError(message=response.text[:500], status_code=response.status_code)
