# PR Reviewer

A bot that reviews GitHub pull requests. When a PR is opened or pushed to, GitHub
sends a webhook; the bot fetches the diff, finds the parts of the repo's own docs
that apply to the change, and asks an LLM (Gemini) for a review. While reviewing,
the model can read files and run a test it writes in a Docker sandbox to confirm a
bug. Each push gets one PR review: inline comments on the lines with problems, a
summary, and follow-ups on earlier findings ("Fixed in <sha>"). A LangGraph
workflow runs the review and remembers each PR between pushes, so later pushes are
reviewed incrementally.

Built by hand as a learning project: an MVP first, then phases that add a diff
parser, a sandboxed test runner, MCP, RAG, structured output with LangGraph, and
production deployment.

## Docs

| Doc | What's in it |
|---|---|
| [Architecture](docs/architecture.md) | The components, the system flowchart, ingestion, the MCP server and host, the sandbox, RAG, trust boundaries, failure handling, the production plan |
| [Review workflow](docs/review-workflow.md) | The LangGraph graph, state vs context, memory per PR and incremental reviews, the prompt, the tool loop, validation and corrections, verified findings |
| [Evaluation](docs/evaluation.md) | The three evals and how they are scored, results, the removed-lines experiment, cost, known limits, and every repo and bug tested |

## Status

| Stage | Status |
|---|---|
| MVP: webhook → diff → one LLM call → PR comment | ✅ |
| Phase 1: solid ingestion (dedupe with TTL, retries, rate limits, replay script) | ✅ |
| Phase 2: diff parser + Docker sandbox | ✅ |
| Phase 3: MCP server for the tools | ✅ built; the MCP Inspector check is still to do |
| Phase 4: RAG over the repo's Markdown docs, with retrieval and review evals | ✅ |
| Phase 5: structured output, LangGraph, memory, inline comments | ✅ |
| Evals: a large eval on real bugs from open-source repos | ✅ baseline + first improvement |
| Phase 6: production (queue + worker, AWS) | ⬜ |

## Results

Measured with Gemini 3.5 flash-lite on the free tier. Details and method in
[docs/evaluation.md](docs/evaluation.md).

| Eval | Result |
|---|---|
| Doc retrieval (sandbox PRs) | recall@5 92%, MRR 0.92, precision 90% (plain vector search: 42%, 0.15, 26%) |
| Planted bugs (12 sandbox PRs, posted reviews) | 15/15 bugs found, the clean PR left clean, the prompt-injection PR flagged and never approved, 0 rejected (422) reviews |
| Real bugs (148 reverted bug fixes from 18 open-source repos in Python, Go and JS/TS, 3 runs each, nothing posted) | bug caught in 42% of reviews and in 51% of cases in at least one run (Go 64%, JS/TS 54%, Python 38%); the 31 fixes themselves got no comment in 86% of reviews |
| Reviewing removed lines (one prompt change) | bugs whose diff only deletes lines (a removed check, guard or cleanup): caught in **52%** of reviews, up from 19% |
| Cost (60 reviews, token counts from the API) | **$0.0018 per review on average, $0.0028 at p95** at Gemini 3.5 Flash-Lite's paid price |

## How it works

```mermaid
flowchart LR
    gh["GitHub<br/>PR opened / pushed"] -- webhook --> wh["Webhook app<br/>verify, filter, 202"]
    wh --> g["LangGraph review<br/>memory per PR"]
    g <--> llm["Gemini"]
    g -- "MCP over HTTP" --> mcp["MCP server<br/>holds the GitHub token"]
    mcp --> api[("GitHub API")]
    mcp --> qd[("Qdrant<br/>repo docs")]
    mcp --> sb[["Docker sandbox<br/>no network"]]
```

```mermaid
flowchart LR
    S((START)) --> FD["fetch_diff"] --> DOCS["find_docs"] --> RV["review"] --> VA["validate"]
    VA -->|"problems, at most 2 corrections"| RV
    VA --> PO["post"] --> RM["remember"] --> E((END))
    FD -->|"nothing new"| E
```

The model never calls GitHub, Docker or the vector DB: it can only ask for two
tools, and host code pins the repo and commit those tools act on. See
[docs/architecture.md](docs/architecture.md) and
[docs/review-workflow.md](docs/review-workflow.md).

## Running it locally

Needs Python 3.12, [uv](https://docs.astral.sh/uv/), Docker and Node (for the smee
relay).

1. `uv sync` (installs CPU-only PyTorch for the embedding model).
2. Build the sandbox image and start Qdrant (bound to localhost: it has no auth):
   ```
   docker build -t pr-reviewer-runner:py3.12 reviewer/sandbox/
   docker run -d --name pr-reviewer-qdrant --restart unless-stopped \
     -p 127.0.0.1:6333:6333 -v pr-reviewer-qdrant:/qdrant/storage qdrant/qdrant:v1.20.3
   ```
3. Create `.env` in the project root:
   ```
   GITHUB_TOKEN=...        # fine-grained PAT: Pull requests R/W, Contents R
   WEBHOOK_SECRET=...      # at least 16 characters; same value as in the GitHub webhook
   GEMINI_API_KEY=...
   GEMINI_MODEL=...        # an API model ID, e.g. gemini-3.5-flash-lite
   MCP_SERVER_TOKEN=...    # at least 32 characters, shared by the webhook and the MCP server:
                           # uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```
   Optional: `QDRANT_URL` (default `http://127.0.0.1:6333`), `MCP_HOST` / `MCP_PORT`
   (default `127.0.0.1:8100`), `REVIEW_MEMORY_PATH` (default
   `data/review_memory.sqlite`).
4. Start the MCP server, the app and the relay in three terminals:
   ```
   uv run python -m reviewer.mcp_server.server
   uv run uvicorn reviewer.ingest.webhook:app --port 8000
   npx smee-client --url <your smee channel URL> --path /webhook/github --port 8000
   ```
   The MCP server loads the embedding model at startup (a few seconds; ~130 MB
   downloaded on first run). A repo's docs are indexed on its first review and
   again whenever its default branch moves.
5. Point the repository's webhook (content type JSON, "Pull requests" events) at
   the smee channel URL, with the same secret.

To test without GitHub, replay a saved webhook:

```
uv run python scripts/replay.py ping
uv run python scripts/replay.py pull_request_opened --delivery-id my-test-1
```

Replaying `pull_request_opened` or `pull_request_synchronize` makes real Gemini
calls and posts a review on the PR in the fixture.

## Tests

```
uv run pytest              # offline: fakes for GitHub, Gemini and Docker; in-memory Qdrant
uv run pytest -m docker    # live: Docker, Qdrant on localhost, PyPI, and E2E_REPO / E2E_HEAD_SHA in .env
```

The offline tests use fake secrets, never the real `.env`.

## Evals

```
uv run python scripts/eval_retrieval.py --all              # doc retrieval, saved diffs
uv run python scripts/eval_reviews.py                      # planted bugs, posted reviews
uv run python scripts/eval_fix_commits.py run --runs 3     # real bugs (needs the MCP server)
uv run python scripts/eval_fix_commits.py score --runs 0 1 2
uv run python scripts/eval_fix_commits.py usage            # tokens and cost per review
```

All the commands and how each eval is scored: [docs/evaluation.md](docs/evaluation.md#running-the-evals).
