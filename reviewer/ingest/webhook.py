from reviewer.ingest.signature import verify_github_signature
from reviewer.config import settings
from reviewer.ingest.events import PREvent
from reviewer.agent.doc_picker import CANDIDATES as DOC_CANDIDATES
from reviewer.agent.doc_picker import pick_docs
from reviewer.agent.mcp_host import (
    PinnedArguments,
    ReviewOutcome,
    ServerToolError,
    checks_section,
    open_review_server,
    review_with_tools,
)
from reviewer.agent.nodes import MAX_DIFF_CHARS, ReviewError
from reviewer.ingest.deduplication import DeliveryStore
from reviewer.diff.parser import DiffParseError, FileDiff, parse_diff
from reviewer.diff.filters import SkippedFile, filter_files

import logging
from fastapi import FastAPI, Request, Response, status, BackgroundTasks, Header, HTTPException
from pydantic import ValidationError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Allowed list of actions 
ALLOWED_ACTIONS = {"opened", "synchronize", "reopened"}


# In-memory store of claimed delivery IDs (lost on restart; see DeliveryStore).
# GitHub can redeliver a webhook (same X-GitHub-Delivery) for up to 3 days,
# so remember IDs at least that long.
DELIVERY_TTL_SECONDS = 3 * 24 * 60 * 60
PROCESSED_DELIVERIES = DeliveryStore(ttl_seconds=DELIVERY_TTL_SECONDS)

app = FastAPI()


def _comment_header(head_sha: str, files: list[FileDiff]) -> str:
    """First lines of the review comment: the reviewed commit and the size of the change."""
    additions = sum(file.additions for file in files)
    deletions = sum(file.deletions for file in files)
    noun = "file" if len(files) == 1 else "files"
    return f"### 🤖 Review of {head_sha[:7]}\n_{len(files)} {noun} changed, +{additions} / −{deletions}_"


def _skipped_section(skipped: list[SkippedFile]) -> str:
    """Comment footer listing every file left out of the review, so nothing is skipped silently.

    Paths come from the PR author: inside a code span an "@name" doesn't ping
    anyone, and a backtick in the path is replaced so it can't end the span early.
    """
    if not skipped:
        return ""
    items = "\n".join(f"- `{file.path.replace('`', "'")}` ({file.reason})" for file in skipped)
    noun = "file" if len(skipped) == 1 else "files"
    return f"\n\n**Not reviewed ({len(skipped)} {noun}):**\n{items}"


async def process_pull_request(delivery_id: str, repo: str, pr_number: int, head_sha: str) -> None:
    '''Background task: review one PR at one commit.

    It receives only the three values the review needs, already validated by the
    endpoint, never the raw payload dict. Everything that touches GitHub or the
    sandbox goes through the MCP server; this task only decides what to do.

    Args:
        delivery_id (str): X-GitHub-Delivery GUID, used for dedupe and log correlation.
        repo (str): "owner/name", e.g. "octo-org/sample-repo".
        pr_number (int): The PR number.
        head_sha (str): The commit the PR points at right now (the one being reviewed).

    Returns:
        None
    '''
    if not PROCESSED_DELIVERIES.claim(delivery_id=delivery_id):
        logger.warning("[%s] Duplicate delivery ignored", delivery_id)
        return

    # On ANY failure, un-mark the delivery so a GitHub "Redeliver" is retried
    # instead of being dropped as a duplicate.
    try:
        logger.info("[%s] Reviewing %s#%s at %s", delivery_id, repo, pr_number, head_sha[:7])
        async with open_review_server() as server:
            diff = await server.get_pr_diff(repo, pr_number)

            try:
                files = parse_diff(diff)
            except DiffParseError as exc:
                # Deterministic: a redelivery fetches the same diff and fails the
                # same way, so the delivery stays claimed (no release) and the PR
                # gets an explicit comment instead of silence or a half review.
                logger.error("[%s] Could not parse the diff of %s#%s: %s", delivery_id, repo, pr_number, exc)
                body = f"### 🤖 Review of {head_sha[:7]}\n\n⚠️ Not reviewed: the diff could not be parsed ({exc})."
                comment_url = await server.post_review_comment(repo, pr_number, body)
                logger.info("[%s] Posted parse-error comment on %s#%s: %s", delivery_id, repo, pr_number, comment_url)
                return

            # Lockfiles, vendored/generated/minified code and binaries never reach the LLM.
            kept, skipped = filter_files(files)
            if skipped:
                logger.info("[%s] Skipping %d of %d files", delivery_id, len(skipped), len(files))

            if any(file.hunks for file in kept):
                # Each FileDiff's `raw` is its exact slice of the diff, so this is
                # a valid diff of only the kept files (the whole diff if none were skipped).
                # The model may read files and run checks, always on this repo and commit.
                pinned = PinnedArguments(repo=repo, pr_number=pr_number, head_sha=head_sha)
                reviewed = "".join(file.raw for file in kept)
                # The repo's own docs that relate to the change: search for candidates,
                # then the model keeps those the change must follow (maybe none).
                # Neither step fails the review: no docs, or the search order, instead.
                docs = []
                if len(reviewed) <= MAX_DIFF_CHARS:
                    candidates = await server.find_repo_docs(repo, reviewed, limit=DOC_CANDIDATES)
                    docs = await pick_docs(reviewed, candidates)
                outcome = await review_with_tools(reviewed, pinned=pinned, server=server, docs=docs)
            else:
                # Nothing left with text lines: only skipped files, renames or mode changes.
                outcome = ReviewOutcome("Nothing to review: this PR has no reviewable text changes.")

            # One review comment per PR, replaced on every push (the server upserts).
            # The checks section is written by host code from the real results.
            body = (
                f"{_comment_header(head_sha, files)}\n\n{outcome.text}"
                f"{checks_section(outcome.checks)}{_skipped_section(skipped)}"
            )
            comment_url = await server.post_review_comment(repo, pr_number, body)
        logger.info("[%s] Posted comment on %s#%s: %s", delivery_id, repo, pr_number, comment_url)

    except ReviewError as exc:
        # LLM review failure due to rate limit issues etc
        PROCESSED_DELIVERIES.release(delivery_id=delivery_id)
        logger.error("[%s] LLM review failed (status=%s): %s", delivery_id, exc.status_code, exc.message)

    except ServerToolError as exc:
        # Expected failure (bad token, 404, GitHub down, reported by the MCP
        # server): one clear line, no traceback.
        PROCESSED_DELIVERIES.release(delivery_id=delivery_id)
        logger.error("[%s] MCP server call failed: %s", delivery_id, exc)

    except Exception:
        # Unexpected failure = a bug in our code: log the full traceback.
        PROCESSED_DELIVERIES.release(delivery_id=delivery_id)
        logger.exception("[%s] Error while processing pull request", delivery_id)


@app.post("/webhook/github", status_code=status.HTTP_202_ACCEPTED)
async def process_github_webhook(request: Request, response: Response, background_tasks: BackgroundTasks, x_hub_signature_256: str | None = Header(default=None),
                                 x_github_event: str = Header(default="unknown"), x_github_delivery: str | None = Header(default=None)) -> dict[str, str]:
    '''Verify, filter and queue a GitHub webhook delivery.

    Returns:
        200 for ping; 202 for everything else that is signed and well-formed
        (queued, or ignored on purpose).

    Raises:
        HTTPException: 401 if the signature is invalid, 400 if a pull_request
        payload doesn't match PREvent.
    '''
    raw_body = await request.body()

    # 1. Verify the HMAC signature before doing anything else.
    if not verify_github_signature(settings.webhook_secret.get_secret_value().encode(), raw_body, x_hub_signature_256):
        logger.warning(
            "[%s] Rejected webhook with invalid signature (event=%s)",
            x_github_delivery,
            x_github_event,
        )
        raise HTTPException(status_code=401, detail="Invalid webhook signature")

    # 2. Decide by event type, in the endpoint, so ignored events never get queued.
    if x_github_event == "ping":
        logger.info("[%s] PING received", x_github_delivery)
        response.status_code = status.HTTP_200_OK
        return {"status": "pong"}

    if x_github_event != "pull_request":
        logger.info("[%s] Ignoring event=%s", x_github_delivery, x_github_event)
        return {"status": "ignored"}

    # The delivery ID is the dedupe key: without it, every such request would
    # share one fake ID and all but the first would be dropped as "duplicates".
    if not x_github_delivery:
        logger.warning("Rejected pull_request without X-GitHub-Delivery")
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Missing X-GitHub-Delivery header")

    # 3. Parse + validate straight from the raw bytes (bad JSON also raises ValidationError).
    try:
        event = PREvent.model_validate_json(raw_body)
    except ValidationError:
        logger.exception("[%s] Invalid pull_request payload", x_github_delivery)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid pull_request payload")

    # 4. Filter on action.
    if event.action not in ALLOWED_ACTIONS:
        logger.info("[%s] Ignoring pull_request action=%s", x_github_delivery, event.action)
        return {"status": "ignored"}

    # 5. Queue only the values the background task needs.
    logger.info(
        "[%s] Queued | repo=%s | action=%s | pr=#%s | author=%s | title=%r",
        x_github_delivery, event.repository.full_name, event.action,
        event.number, event.pull_request.user.login, event.pull_request.title,
    )
    background_tasks.add_task(
        process_pull_request,
        x_github_delivery,
        event.repository.full_name,
        event.number,
        event.pull_request.head.sha,
    )
    return {"status": "queued"}
