"""What the review graph keeps: memory per PR (saved), and the live objects of one run (not saved).

The checkpointer saves `ReviewState` after every step, keyed by the PR
(thread_id "owner/name#number"), so the next push to the same PR starts from
what the last review left: the commit it reviewed and the findings still open.
Only plain data goes in it. The MCP connection, the model conversation and the
parsed diff live in `RunContext`, which exists for one run only.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Required, TypedDict

from reviewer.agent.doc_picker import pick_docs
from reviewer.agent.mcp_host import GenerateFn, PinnedArguments, ReviewOutcome, ReviewServer, ReviewSession
from reviewer.agent.nodes import generate
from reviewer.agent.validator import Validated
from reviewer.diff.filters import SkippedFile
from reviewer.diff.parser import FileDiff
from reviewer.rag.models import RepoDoc


class ReviewState(TypedDict, total=False):
    # Memory: kept from one run to the next.
    last_reviewed_sha: str | None
    open_findings: list[dict]  # OpenFinding.model_dump() each, oldest first
    next_finding_id: int

    # This run: set from the webhook event at the start of every run.
    repo: Required[str]
    pr_number: Required[int]
    head_sha: Required[str]
    # Steps write these; routing reads them.
    corrections: int  # times the model was asked to correct its findings
    has_problems: bool  # the last validation found something the model should fix
    done: bool  # nothing further to do (parse error, nothing new to review)
    posted_url: str


@dataclass
class RunContext:
    """One run's live objects (never checkpointed)."""

    server: ReviewServer
    pinned: PinnedArguments
    generate_fn: GenerateFn = generate  # the model call (tests script it)
    pick: Callable[[str, list[RepoDoc]], Awaitable[list[RepoDoc]]] = pick_docs  # chooses doc sections
    since_sha: str | None = None  # reviewing only the commits after this one
    files: list[FileDiff] = field(default_factory=list)  # every file in the (new) diff
    kept: list[FileDiff] = field(default_factory=list)  # the files sent to the model
    skipped: list[SkippedFile] = field(default_factory=list)
    docs: list[RepoDoc] = field(default_factory=list)
    session: ReviewSession | None = None
    outcome: ReviewOutcome | None = None
    validated: Validated | None = None
    note: str | None = None  # posted instead of findings (e.g. nothing reviewable)
    comment_ids: list[int | None] = field(default_factory=list)  # GitHub ids of the posted inline comments


def thread_id(repo: str, pr_number: int) -> str:
    return f"{repo}#{pr_number}"
