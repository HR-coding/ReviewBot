"""The repo docs a review receives, as they cross the MCP boundary (server → host)."""

from pydantic import BaseModel


class RepoDoc(BaseModel):
    """One section of a Markdown file from the repo's default branch."""

    path: str
    heading_path: str  # "docs/security.md > Security > SQL"
    start_line: int
    end_line: int
    text: str
    score: float  # cosine similarity to the closest per-file query


class RepoDocs(BaseModel):
    """Structured tool output must be an object, so the list is wrapped."""

    docs: list[RepoDoc] = []
