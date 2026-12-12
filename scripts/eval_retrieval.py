"""Offline retrieval eval: saved diffs against a local copy of the docs. No network.

    uv run python scripts/eval_retrieval.py [--truth .claude/evals/truth.toml] [--save]

The truth file's folder must hold `corpus/` (the repo's Markdown files, same
paths as in the repo) and the diffs the cases name. The index is in memory and
uses the real embedding model, so the numbers match what reviews would get.
--save writes the results to <truth folder>/results/offline-<time>.json.
"""

import argparse
import asyncio
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from qdrant_client import AsyncQdrantClient

from reviewer.config import PROJECT_ROOT
from reviewer.rag.chunker import chunk_markdown
from reviewer.rag.corpus import collect_docs
from reviewer.rag.embedder import BgeEmbedder
from reviewer.agent.doc_picker import pick_docs
from reviewer.rag.evaluation import paced
from reviewer.rag.evaluation import VARIANTS, EvalCase, load_cases, report_variants, run_variants
from reviewer.rag.reranker import BgeReranker
from reviewer.rag.index import DocIndex

DEFAULT_TRUTH = PROJECT_ROOT / ".claude" / "evals" / "truth.toml"
EVAL_REPO = "eval/offline"  # the in-memory index's name for the corpus
EVAL_SHA = "0" * 40

# The free Gemini tier allows 15 requests a minute: stay under it so no case
# silently falls back to the search order.
PICK_INTERVAL = 4.5


async def evaluate(truth: Path, names: list[str]) -> tuple[str, dict]:
    cases = [case for case in load_cases(truth) if case.diff_file is not None]
    docs = collect_docs(truth.parent / "corpus")
    chunks = [chunk for doc in docs for chunk in chunk_markdown(doc.path, doc.text)]

    client = AsyncQdrantClient(":memory:")
    try:
        index = DocIndex(client, BgeEmbedder())
        await index.ensure_collection()
        await index.index_repo(EVAL_REPO, EVAL_SHA, chunks)

        async def read_diff(case: EvalCase) -> str:
            assert case.diff_file is not None
            return case.diff_file.read_text(encoding="utf-8")

        raw = await run_variants(index, EVAL_REPO, cases, read_diff, names, BgeReranker, pick=paced(pick_docs, PICK_INTERVAL))
    finally:
        await client.close()

    report, data = report_variants(raw)
    header = f"Offline retrieval eval: {len(docs)} docs, {len(chunks)} chunks, {len(cases)} cases\n\n"
    return header + report, data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--truth", type=Path, default=DEFAULT_TRUTH)
    parser.add_argument("--variant", nargs="+", choices=list(VARIANTS), default=["baseline"], help="configurations to run")
    parser.add_argument("--all", action="store_true", help="run every variant and compare them")
    parser.add_argument("--save", action="store_true", help="write the results as JSON next to the truth file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    names = list(VARIANTS) if args.all else args.variant
    report, data = asyncio.run(evaluate(args.truth, names))
    print(report)
    if args.save:
        out = args.truth.parent / "results" / f"offline-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
