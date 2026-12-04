"""GitHub REST API access: the client, its errors, and checks for values that go into API URLs.

Import from here (`from reviewer.github import GitHubClient`); the submodules are:

- `client.py`: `GitHubClient`, one method per API call.
- `retry.py`: when a failed request is retried, and how long to wait.
- `errors.py`: `GitHubAPIError` and its subclasses.
- `validation.py`: `is_valid_repo`.
"""

from reviewer.github.client import COMMENT_MARKER, MAX_COMMENT_PAGES, GitHubClient
from reviewer.github.errors import GitHubAPIError, ResponseTooLargeError
from reviewer.github.validation import is_valid_repo

__all__ = [
    "COMMENT_MARKER",
    "MAX_COMMENT_PAGES",
    "GitHubAPIError",
    "GitHubClient",
    "ResponseTooLargeError",
    "is_valid_repo",
]
