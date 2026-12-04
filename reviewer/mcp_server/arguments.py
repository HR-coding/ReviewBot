"""Types for tool arguments.

Tool arguments are untrusted: the model chose them after reading the PR. Each
type is validated before the tool body runs, and its description is shown to
the model in the tool's schema.
"""

from typing import Annotated

from pydantic import AfterValidator, Field

from reviewer.github import is_valid_repo


def _check_repo(repo: str) -> str:
    if not is_valid_repo(repo):
        raise ValueError("must be a GitHub repository as owner/name")
    return repo


Repo = Annotated[str, Field(description="GitHub repository, owner/name"), AfterValidator(_check_repo)]
PRNumber = Annotated[int, Field(gt=0)]
