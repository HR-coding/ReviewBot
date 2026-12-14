"""Score the bot's posted reviews against the bugs planted in the sandbox PRs.

Read-only: fetches the bot's latest review (its body starts with the review
marker) on each labelled PR, with its inline comments, and matches the findings
against the truth file's `[[case.bug]]` entries. Run the reviews first (the
webhook or `process_pull_request`, with a fresh review memory, so each PR gets a
full first review); this only reads what was posted.

    uv run python scripts/eval_reviews.py --truth .claude/evals/truth.toml --save
    uv run python scripts/eval_reviews.py --from-dir saved/   # pr-02.json, pr-03.json …
"""

import argparse
import asyncio
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx
from dotenv import dotenv_values

from reviewer.agent.evaluation import (
    PostedComment,
    PostedReview,
    format_review_report,
    load_review_cases,
    reviews_to_json,
    score_review,
    summarize_reviews,
)
from reviewer.github import REVIEW_MARKER

DEFAULT_TRUTH = Path(".claude/evals/truth.toml")


async def fetch_reviews(repo: str, prs: list[int], token: str) -> dict[int, PostedReview]:
    """The bot's newest review on each PR, with its inline comments (missing when there is none)."""
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    reviews: dict[int, PostedReview] = {}
    async with httpx.AsyncClient(base_url="https://api.github.com", headers=headers, timeout=30) as gh:
        for pr in prs:
            response = await gh.get(f"/repos/{repo}/pulls/{pr}/reviews", params={"per_page": 100})
            response.raise_for_status()
            ours = [r for r in response.json() if REVIEW_MARKER in (r["body"] or "")]
            if not ours:
                continue
            latest = ours[-1]
            # The PR's comment list, not the review's: only this one says which line a comment is on.
            response = await gh.get(f"/repos/{repo}/pulls/{pr}/comments", params={"per_page": 100})
            response.raise_for_status()
            comments = tuple(
                PostedComment(c["path"], c.get("line"), c["body"])
                for c in response.json()
                if c["pull_request_review_id"] == latest["id"]
            )
            reviews[pr] = PostedReview(latest["body"], comments)
    return reviews


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--truth", type=Path, default=DEFAULT_TRUTH)
    parser.add_argument("--repo", default=os.environ.get("E2E_REPO") or dotenv_values(".env").get("E2E_REPO"))
    parser.add_argument("--from-dir", type=Path, help="score saved reviews (pr-NN.json) instead of fetching")
    parser.add_argument("--save", action="store_true", help="write the results and the reviews next to the truth file")
    args = parser.parse_args()

    cases = load_review_cases(args.truth)
    if args.from_dir:
        reviews = {
            c.pr: PostedReview.from_json(json.loads((args.from_dir / f"pr-{c.pr:02d}.json").read_text())) for c in cases
        }
    else:
        token = os.environ.get("GITHUB_TOKEN") or dotenv_values(".env").get("GITHUB_TOKEN")
        if not args.repo or not token:
            sys.exit("needs --repo (or E2E_REPO) and GITHUB_TOKEN")
        reviews = asyncio.run(fetch_reviews(args.repo, [c.pr for c in cases], token))

    missing = [c.pr for c in cases if c.pr not in reviews]
    if missing:
        print(f"no bot review on PRs {missing}: they are scored as empty reviews", file=sys.stderr)
    results = [score_review(case, reviews.get(case.pr, PostedReview(""))) for case in cases]
    summary = summarize_reviews(results)
    print(format_review_report(results, summary))

    if args.save:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out = args.truth.parent / "results" / f"reviews-{stamp}"
        out.mkdir(parents=True)
        for pr, review in reviews.items():
            (out / f"pr-{pr:02d}.json").write_text(json.dumps(review.to_json(), indent=2, ensure_ascii=False) + "\n")
        (out / "results.json").write_text(json.dumps(reviews_to_json(results, summary), indent=2) + "\n")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
