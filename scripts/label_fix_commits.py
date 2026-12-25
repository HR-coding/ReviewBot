"""Ask Gemini to label a sample of mined fix commits (a first pass; a person checks every case).

    uv run python scripts/label_fix_commits.py .claude/evals/large/candidates.jsonl \
        --clones data/eval-repos --out .claude/evals/large/labels.jsonl

The sample per language group (python, go, js/ts) is every security candidate
plus a seeded random spread of the rest, at most --per-repo from one repo.
Gemini sees each fix's source diff and message, several per call, and says
whether it fixes a real bug, which category, whether a reviewer could see the
bug from the diff alone, and what the bug was. Labels already in --out are kept,
so a run stopped by the quota continues where it stopped, and a second run
(say with --match for a thin category) samples only commits not yet labelled.
"""

import argparse
import asyncio
import json
import random
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Literal

from google.genai import types
from pydantic import BaseModel

from reviewer.agent.nodes import ReviewError, generate

GROUPS = {"python": "python", "go": "go", "javascript": "js/ts", "typescript": "js/ts"}
Category = Literal["security", "logic", "error-handling", "resource", "concurrency", "performance", "api-misuse", "none"]
BATCH = 8
MAX_DIFF_CHARS = 3_000
INTERVAL = 5.0

PROMPT = """You label commits for a code-review benchmark. Each <commit> has a message and the
diff of its source files (tests left out). For each commit, answer:

- real_bug: does this commit fix a real defect in behaviour (wrong result, crash, security hole,
  leak, race, hang, error ignored, wrong API use, big slowdown)? False for refactors, features,
  new options, docs, typing, style, test-only, build or compatibility shims.
- category: the defect's kind (security, logic, error-handling, resource, concurrency, performance,
  api-misuse), or none if real_bug is false.
- visible_in_diff: could a careful reviewer who sees the REVERSE of this diff (a pull request that
  turns the fixed code back into the buggy code) spot the bug from that diff alone, without the
  issue tracker or knowledge of other files?
- bug: one sentence saying what is wrong in the BUGGY (pre-fix) code.
"""


class Label(BaseModel):
    id: int
    real_bug: bool
    category: Category
    visible_in_diff: bool
    bug: str


class Labels(BaseModel):
    labels: list[Label]


def source_diff(clones: Path, case: dict) -> str:
    clone = clones / case["repo"].replace("/", "_", 1)
    return subprocess.run(
        ["git", "-C", str(clone), "diff", case["parent"], case["sha"], "--", *case["files"]],
        check=True, capture_output=True, text=True, errors="replace",
    ).stdout


def sample(candidates: list[dict], *, per_group: int, per_repo: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_group: dict[str, list[dict]] = defaultdict(list)
    for c in candidates:
        by_group[GROUPS[c["language"]]].append(c)
    chosen = []
    for group, cases in sorted(by_group.items()):
        security = [c for c in cases if c["security"]]
        rest = [c for c in cases if not c["security"]]
        rng.shuffle(rest)
        taken: dict[str, int] = defaultdict(int)
        picked = list(security)
        for c in rest:
            if len(picked) >= per_group:
                break
            if taken[c["repo"]] < per_repo:
                taken[c["repo"]] += 1
                picked.append(c)
        print(f"{group}: {len(picked)} sampled ({len(security)} security) of {len(cases)}")
        chosen += picked
    return chosen


async def label_batch(batch: list[dict], diffs: list[str]) -> list[Label]:
    parts = []
    for i, (case, diff) in enumerate(zip(batch, diffs, strict=True)):
        message = f"{case['subject']}\n\n{case['body']}"[:800]
        parts.append(f'<commit id="{i}">\n<message>\n{message}\n</message>\n<diff>\n{diff[:MAX_DIFF_CHARS]}\n</diff>\n</commit>')
    config = types.GenerateContentConfig(
        system_instruction=PROMPT,
        response_mime_type="application/json",
        response_schema=Labels,
        temperature=0,
    )
    response = await generate([types.Content(role="user", parts=[types.Part(text="\n\n".join(parts))])], config)
    parsed = response.parsed if isinstance(response.parsed, Labels) else Labels.model_validate_json(response.text or "")
    return parsed.labels


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("--clones", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=130)
    parser.add_argument("--per-repo", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--match", help="only candidates whose message matches this regex (e.g. to fill a thin category)")
    args = parser.parse_args()

    candidates = [json.loads(line) for line in args.candidates.read_text().splitlines()]
    if args.out.exists():
        labelled = {json.loads(line)["sha"] for line in args.out.read_text().splitlines()}
        candidates = [c for c in candidates if c["sha"] not in labelled]
    if args.match:
        pattern = re.compile(args.match, re.I)
        candidates = [c for c in candidates if pattern.search(f"{c['subject']}\n{c['body']}")]
    chosen = sample(candidates, per_group=args.per_group, per_repo=args.per_repo, seed=args.seed)
    done = set()
    if args.out.exists():
        done = {json.loads(line)["sha"] for line in args.out.read_text().splitlines()}
    todo = [c for c in chosen if c["sha"] not in done]
    print(f"{len(todo)} to label ({len(done)} already labelled)")

    for start in range(0, len(todo), BATCH):
        batch = todo[start : start + BATCH]
        diffs = [source_diff(args.clones, c) for c in batch]
        for attempt in range(5):
            try:
                labels = await label_batch(batch, diffs)
                break
            except ReviewError as err:
                wait = 65 if err.status_code == 429 else 10
                print(f"  Gemini error ({err.status_code}): waiting {wait}s")
                await asyncio.sleep(wait)
        else:
            raise SystemExit("Gemini keeps failing; run again later to continue")
        by_id = {label.id: label for label in labels}
        with args.out.open("a") as out:
            for i, case in enumerate(batch):
                label = by_id.get(i)
                if label is None:
                    continue
                out.write(json.dumps({**case, **label.model_dump(exclude={"id"})}) + "\n")
        print(f"  labelled {min(start + BATCH, len(todo))}/{len(todo)}", flush=True)
        await asyncio.sleep(INTERVAL)


if __name__ == "__main__":
    asyncio.run(main())
