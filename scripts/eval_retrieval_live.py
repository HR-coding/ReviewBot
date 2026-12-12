"""Live retrieval eval: the sandbox repo's real PRs against the real docs index.

    uv run python scripts/eval_retrieval_live.py [--repo owner/name] [--truth …] [--save]

Needs GITHUB_TOKEN, the Qdrant server (settings.qdrant_url) and a repo: --repo,
or E2E_REPO in the environment or .env. Only cases with a `pr` run. The index is
brought up to date with the repo's default branch first (as a review would),
then every PR's diff is fetched from GitHub and retrieved for. Nothing is
written to GitHub.
"""

import argparse
import asyncio
import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

from dotenv import dotenv_values
from qdrant_client import AsyncQdrantClient

from reviewer.config import PROJECT_ROOT, settings
from reviewer.github import GitHubClient
from reviewer.rag.embedder import BgeEmbedder
from reviewer.agent.doc_picker import pick_docs
from reviewer.rag.evaluation import paced
from reviewer.rag.evaluation import VARIANTS, EvalCase, load_cases, report_variants, run_variants
from reviewer.rag.reranker import BgeReranker
from reviewer.rag.index import DocIndex
from reviewer.rag.refresh import ensure_indexed

DEFAULT_TRUTH = PROJECT_ROOT / ".claude" / "evals" / "truth.toml"


def default_repo() -> str | None:
    return os.environ.get("E2E_REPO") or dotenv_values(PROJECT_ROOT / ".env").get("E2E_REPO")

# The free Gemini tier allows 15 requests a minute: stay under it so no case
# silently falls back to the search order.
PICK_INTERVAL = 4.5


async def evaluate(truth: Path, repo: str, names: list[str]) -> tuple[str, dict]:
    cases = [case for case in load_cases(truth) if case.pr is not None]
    client = AsyncQdrantClient(url=settings.qdrant_url)
    try:
        index = DocIndex(client, BgeEmbedder())
        await index.ensure_collection()
        async with GitHubClient(settings.github_token.get_secret_value()) as gh:
            head = await ensure_indexed(repo, gh=gh, index=index)

            async def fetch_diff(case: EvalCase) -> str:
                assert case.pr is not None
                return await gh.get_pr_diff(repo, case.pr)

            raw = await run_variants(index, repo, cases, fetch_diff, names, BgeReranker, pick=paced(pick_docs, PICK_INTERVAL))
    finally:
        await client.close()

    report, data = report_variants(raw)
    header = f"Live retrieval eval: {repo} default branch at {head[:7]}, {len(cases)} cases\n\n"
    return header + report, data | {"repo_head": head}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=default_repo(), help="owner/name (default: E2E_REPO)")
    parser.add_argument("--truth", type=Path, default=DEFAULT_TRUTH)
    parser.add_argument("--variant", nargs="+", choices=list(VARIANTS), default=["baseline"], help="configurations to run")
    parser.add_argument("--all", action="store_true", help="run every variant and compare them")
    parser.add_argument("--save", action="store_true", help="write the results as JSON next to the truth file")
    args = parser.parse_args()
    if not args.repo:
        parser.error("no repo: pass --repo or set E2E_REPO")
    logging.basicConfig(level=logging.WARNING)

    names = list(VARIANTS) if args.all else args.variant
    report, data = asyncio.run(evaluate(args.truth, args.repo, names))
    print(report)
    if args.save:
        out = args.truth.parent / "results" / f"live-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
