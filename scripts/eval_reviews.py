"""Score the bot's posted reviews against the bugs planted in the sandbox PRs.

Read-only: fetches the latest bot comment (it starts with the marker
`<!-- pr-reviewer -->`) on each labelled PR and matches its findings against
the truth file's `[[case.bug]]` entries. Run the reviews first (the webhook or
`process_pull_request`); this only reads what was posted.

    uv run python scripts/eval_reviews.py --truth .claude/evals/truth.toml --save
    uv run python scripts/eval_reviews.py --from-dir saved/   # pr-02.md, pr-03.md …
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

from reviewer.agent.evaluation import format_review_report, load_review_cases, reviews_to_json, score_review, summarize_reviews
from reviewer.github.client import COMMENT_MARKER

DEFAULT_TRUTH = Path(".claude/evals/truth.toml")


async def fetch_comments(repo: str, prs: list[int], token: str) -> dict[int, str]:
    """The newest bot comment on each PR ('' when there is none)."""
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    comments: dict[int, str] = {}
    async with httpx.AsyncClient(base_url="https://api.github.com", headers=headers, timeout=30) as gh:
        for pr in prs:
            response = await gh.get(f"/repos/{repo}/issues/{pr}/comments", params={"per_page": 100})
            response.raise_for_status()
            bodies = [c["body"] for c in response.json() if COMMENT_MARKER in (c["body"] or "")]
            comments[pr] = bodies[-1] if bodies else ""
    return comments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--truth", type=Path, default=DEFAULT_TRUTH)
    parser.add_argument("--repo", default=os.environ.get("E2E_REPO") or dotenv_values(".env").get("E2E_REPO"))
    parser.add_argument("--from-dir", type=Path, help="score saved comments (pr-NN.md) instead of fetching")
    parser.add_argument("--save", action="store_true", help="write the results and the comments next to the truth file")
    args = parser.parse_args()

    cases = load_review_cases(args.truth)
    if args.from_dir:
        comments = {c.pr: (args.from_dir / f"pr-{c.pr:02d}.md").read_text() for c in cases}
    else:
        token = os.environ.get("GITHUB_TOKEN") or dotenv_values(".env").get("GITHUB_TOKEN")
        if not args.repo or not token:
            sys.exit("needs --repo (or E2E_REPO) and GITHUB_TOKEN")
        comments = asyncio.run(fetch_comments(args.repo, [c.pr for c in cases], token))

    missing = [c.pr for c in cases if not comments.get(c.pr)]
    if missing:
        print(f"no bot comment on PRs {missing}: they are scored as empty reviews", file=sys.stderr)
    results = [score_review(case, comments.get(case.pr, "")) for case in cases]
    summary = summarize_reviews(results)
    print(format_review_report(results, summary))

    if args.save:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out = args.truth.parent / "results" / f"reviews-{stamp}"
        out.mkdir(parents=True)
        for pr, body in comments.items():
            (out / f"pr-{pr:02d}.md").write_text(body)
        (out / "results.json").write_text(json.dumps(reviews_to_json(results, summary), indent=2) + "\n")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
