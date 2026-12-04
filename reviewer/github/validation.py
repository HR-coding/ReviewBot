"""Checks for values that end up in GitHub API URLs.

They come from webhooks or from the model, so they are checked before any
request is built: a value that isn't what it claims to be could point the
request at a different endpoint, repository or commit.
"""

import re

# "owner/name" goes into URL paths, so only GitHub's own characters are allowed.
# Owners have no dots; a name may (".github"), but "." and ".." would let httpx
# normalise "/repos/../x" into "/x", a path outside /repos/.
_REPO = re.compile(r"^[A-Za-z0-9-]{1,39}/[A-Za-z0-9_.-]{1,100}$")

# A full commit sha, as GitHub sends it in webhooks (lowercase). Short shas and
# branch names are refused: the reviewed code must be pinned to one commit.
_SHA = re.compile(r"^[0-9a-f]{40}$")

MAX_REPO_PATH_LENGTH = 1024


def is_valid_repo(repo: str) -> bool:
    """True if `repo` is a GitHub "owner/name" that is safe to put in an API path."""
    return bool(_REPO.match(repo)) and repo.split("/")[1] not in (".", "..")


def is_valid_sha(sha: str) -> bool:
    """True if `sha` is a full 40-character lowercase commit sha."""
    return bool(_SHA.match(sha))


def is_valid_repo_path(path: str) -> bool:
    """True if `path` is a plain relative path inside a repository ("src/app.py").

    Refused: absolute paths, backslashes, control characters, and empty, "." or
    ".." segments. httpx normalises "/contents/../x" into "/x", so a ".."
    would leave /contents/; percent-encoding does not encode dots.
    """
    if not 0 < len(path) <= MAX_REPO_PATH_LENGTH:
        return False
    if path.startswith("/") or "\\" in path:
        return False
    if any(ord(char) < 32 or ord(char) == 127 for char in path):
        return False
    return all(segment not in ("", ".", "..") for segment in path.split("/"))
