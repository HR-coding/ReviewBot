from reviewer.ingest.signature import verify_github_signature
from reviewer.config import settings
from reviewer.ingest.events import PREvent
from reviewer.agent.doc_picker import pick_docs
from reviewer.agent.graph import build_graph
from reviewer.agent.mcp_host import PinnedArguments, ServerToolError, open_review_server
from reviewer.agent.memory import open_memory
from reviewer.agent.nodes import ReviewError, generate
from reviewer.agent.state import RunContext, thread_id
from reviewer.agent.usage import track_usage
from reviewer.ingest.deduplication import DeliveryStore

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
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


_PR_LOCKS: dict[str, asyncio.Lock] = {}


@contextlib.asynccontextmanager
async def _pr_lock(thread: str) -> AsyncIterator[None]:
    """One review at a time per PR, in this process (Phase 6's queue orders them across workers)."""
    lock = _PR_LOCKS.setdefault(thread, asyncio.Lock())
    async with lock:
        yield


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
    # instead of being dropped as a duplicate. Memory only changes after a
    # successful post, so a failed run leaves it as it was.
    try:
        logger.info("[%s] Reviewing %s#%s at %s", delivery_id, repo, pr_number, head_sha[:7])
        pinned = PinnedArguments(repo=repo, pr_number=pr_number, head_sha=head_sha)
        thread = thread_id(repo, pr_number)
        # Two pushes to one PR must not interleave: each run reads and writes its memory.
        with track_usage() as usage:
            async with _pr_lock(thread), open_review_server() as server, open_memory() as memory:
                graph = build_graph().compile(checkpointer=memory)
                state = await graph.ainvoke(
                    {"repo": repo, "pr_number": pr_number, "head_sha": head_sha, "done": False, "posted_url": ""},
                    {"configurable": {"thread_id": thread}},
                    context=RunContext(server=server, pinned=pinned, generate_fn=generate, pick=pick_docs),
                )
        logger.info("[%s] Model usage for %s#%s: %s", delivery_id, repo, pr_number, usage.describe())
        if state.get("posted_url"):
            logger.info("[%s] Posted review on %s#%s: %s", delivery_id, repo, pr_number, state["posted_url"])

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
