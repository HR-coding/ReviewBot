"""The review of one push, as a LangGraph workflow with memory per PR.

    fetch_diff ──(nothing new / unparseable)──> END
        │
    find_docs ──> review ──> validate ──(problems, < MAX_CORRECTIONS)──> review
                                │
                              post ──> remember ──> END

fetch_diff   only the commits pushed since the last review (compare API), or the
             whole PR the first time, after a force-push, if GitHub can't compare,
             or if a pushed commit merges another branch in (its changes aren't the PR's)
find_docs    repo doc candidates, then the model picks those that apply
review       the tool loop; on a retry, the same conversation is asked to correct
validate     host checks against the diff (validator.py)
post         one review: inline comments + summary; "Fixed in" replies to old threads
remember     the reviewed commit and the findings still open, for the next push

Memory (ReviewState) is saved by the checkpointer per PR; live objects stay in
the run's RunContext. A failure raises out of the graph (ReviewError,
ServerToolError), memory is unchanged, and a redelivery runs it again.
"""

import logging
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from reviewer.agent.doc_picker import CANDIDATES as DOC_CANDIDATES
from reviewer.agent.mcp_host import ReviewSession, ServerToolError
from reviewer.agent.nodes import MAX_DIFF_CHARS
from reviewer.agent.render import comment_body, fixed_reply, summary_body
from reviewer.agent.schemas import OpenFinding
from reviewer.agent.state import ReviewState, RunContext
from reviewer.agent.validator import MAX_CORRECTIONS, Validated, validate
from reviewer.diff.filters import filter_files
from reviewer.diff.parser import DiffParseError, parse_diff

logger = logging.getLogger(__name__)

# What a step returns: only the state keys it changes.
Update = dict[str, Any]

NOTHING_TO_REVIEW = "Nothing to review: this push has no reviewable text changes."


async def fetch_diff(state: ReviewState, runtime: Runtime[RunContext]) -> Update:
    ctx = runtime.context
    repo, pr, head = state["repo"], state["pr_number"], state["head_sha"]
    last = state.get("last_reviewed_sha")
    if last == head:
        logger.info("%s#%s at %s was already reviewed; nothing new", repo, pr, head[:7])
        return {"done": True}

    diff: str | None = None
    if last:
        try:
            compared = await ctx.server.get_compare_diff(repo, last, head)
        except ServerToolError as err:
            logger.info("Can't compare %s...%s (%s); reviewing the whole PR", last[:7], head[:7], err)
        else:
            if compared.status != "ahead":
                logger.info("%s...%s is %r (history rewritten?); reviewing the whole PR", last[:7], head[:7], compared.status)
            elif compared.includes_merge:
                logger.info("%s...%s merges another branch in; reviewing the whole PR", last[:7], head[:7])
            else:
                diff, ctx.since_sha = compared.diff, last
    if diff is None:
        diff = await ctx.server.get_pr_diff(repo, pr)

    try:
        ctx.files = parse_diff(diff)
    except DiffParseError as exc:
        # Deterministic: a redelivery would fail the same way, so say so on the PR.
        logger.error("Could not parse the diff of %s#%s: %s", repo, pr, exc)
        body = f"### 🤖 Review of {head[:7]}\n\n⚠️ Not reviewed: the diff could not be parsed ({exc})."
        url, _ = await ctx.server.post_review(repo, pr, head, body, [])
        return {"done": True, "posted_url": url}
    ctx.kept, ctx.skipped = filter_files(ctx.files)
    return {"done": False, "corrections": 0, "has_problems": False}


async def find_docs(state: ReviewState, runtime: Runtime[RunContext]) -> Update:
    ctx = runtime.context
    if not any(f.hunks for f in ctx.kept):
        ctx.note = NOTHING_TO_REVIEW
        return {}
    reviewed = _reviewed_diff(ctx)
    if len(reviewed) <= MAX_DIFF_CHARS:
        candidates = await ctx.server.find_repo_docs(state["repo"], reviewed, limit=DOC_CANDIDATES)
        ctx.docs = await ctx.pick(reviewed, candidates)
    return {}


async def review(state: ReviewState, runtime: Runtime[RunContext]) -> Update:
    ctx = runtime.context
    if ctx.note:
        return {}
    if ctx.session is None:
        ctx.session = ReviewSession(
            _reviewed_diff(ctx),
            pinned=ctx.pinned,
            server=ctx.server,
            docs=ctx.docs,
            previous=_open(state),
            generate_fn=ctx.generate_fn,
        )
        ctx.outcome = await ctx.session.review()
        return {}
    assert ctx.validated is not None
    logger.info("Asking the model to correct %d problems", len(ctx.validated.problems))
    ctx.outcome = await ctx.session.correct(ctx.validated.problems)
    return {"corrections": state.get("corrections", 0) + 1}


async def validate_findings(state: ReviewState, runtime: Runtime[RunContext]) -> Update:
    ctx = runtime.context
    if ctx.note or ctx.outcome is None or ctx.outcome.note:
        ctx.note = ctx.note or (ctx.outcome.note if ctx.outcome else None)
        ctx.validated = Validated()
        return {"has_problems": False}
    ctx.validated = validate(
        ctx.outcome.result,
        ctx.kept,
        previous=_open(state),
        confirmed=[c.finding for c in ctx.outcome.checks if c.result.status == "failed"],
    )
    if ctx.validated.problems:
        logger.info("Validation: %s", "; ".join(ctx.validated.problems))
    return {"has_problems": bool(ctx.validated.problems)}


def after_validate(state: ReviewState) -> str:
    if state.get("has_problems") and state.get("corrections", 0) < MAX_CORRECTIONS:
        return "review"
    return "post"


async def post(state: ReviewState, runtime: Runtime[RunContext]) -> Update:
    ctx = runtime.context
    repo, pr, head = state["repo"], state["pr_number"], state["head_sha"]
    v = ctx.validated or Validated()
    previous = _open(state)
    fixed = [p for p in previous if p.id in v.fixed_previous]
    still_open = [p for p in previous if p.id not in v.fixed_previous]
    body = summary_body(
        head_sha=head,
        files=ctx.files,
        inline=v.inline,
        outside_diff=v.summary,
        over_cap=v.over_cap,
        fixed=fixed,
        still_open=still_open,
        checks=ctx.outcome.checks if ctx.outcome else [],
        skipped=ctx.skipped,
        since_sha=ctx.since_sha,
        note=ctx.note,
    )
    comments = [{"path": f.path, "line": f.line, "body": comment_body(f)} for f in v.inline]
    url, comment_ids = await ctx.server.post_review(repo, pr, head, body, comments)
    ctx.comment_ids = comment_ids
    for finding in fixed:
        if finding.comment_id is None:
            continue
        try:
            await ctx.server.reply_to_review_comment(repo, pr, finding.comment_id, fixed_reply(head))
        except ServerToolError as err:  # the review is posted; a missing reply isn't worth failing it
            logger.warning("Could not mark finding %d fixed on %s#%s: %s", finding.id, repo, pr, err)
    return {"posted_url": url}


async def remember(state: ReviewState, runtime: Runtime[RunContext]) -> Update:
    ctx = runtime.context
    v = ctx.validated or Validated()
    next_id = state.get("next_finding_id", 1)
    still_open = [p for p in _open(state) if p.id not in v.fixed_previous]
    new: list[OpenFinding] = []
    ids = ctx.comment_ids + [None] * (len(v.inline) - len(ctx.comment_ids))
    for finding, comment_id in [*zip(v.inline, ids, strict=True), *((f, None) for f in v.summary)]:
        new.append(
            OpenFinding(
                id=next_id,
                path=finding.path,
                line=finding.line,
                severity=finding.severity,
                category=finding.category,
                title=finding.title,
                first_seen_sha=state["head_sha"],
                comment_id=comment_id,
            )
        )
        next_id += 1
    return {
        "last_reviewed_sha": state["head_sha"],
        "open_findings": [f.model_dump() for f in still_open + new],
        "next_finding_id": next_id,
    }


def build_graph() -> "StateGraph[ReviewState, RunContext, ReviewState, ReviewState]":
    graph = StateGraph(ReviewState, context_schema=RunContext)
    graph.add_node("fetch_diff", fetch_diff)
    graph.add_node("find_docs", find_docs)
    graph.add_node("review", review)
    graph.add_node("validate", validate_findings)
    graph.add_node("post", post)
    graph.add_node("remember", remember)
    graph.add_edge(START, "fetch_diff")
    graph.add_conditional_edges("fetch_diff", lambda s: END if s.get("done") else "find_docs", ["find_docs", END])
    graph.add_edge("find_docs", "review")
    graph.add_edge("review", "validate")
    graph.add_conditional_edges("validate", after_validate, ["review", "post"])
    graph.add_edge("post", "remember")
    graph.add_edge("remember", END)
    return graph


def _open(state: ReviewState) -> list[OpenFinding]:
    return [OpenFinding.model_validate(f) for f in state.get("open_findings", [])]


def _reviewed_diff(ctx: RunContext) -> str:
    # Each FileDiff's raw is its exact slice: joined, a valid diff of only the kept files.
    return "".join(f.raw for f in ctx.kept)

