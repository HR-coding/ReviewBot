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


def is_valid_repo(repo: str) -> bool:
    """True if `repo` is a GitHub "owner/name" that is safe to put in an API path."""
    return bool(_REPO.match(repo)) and repo.split("/")[1] not in (".", "..")
