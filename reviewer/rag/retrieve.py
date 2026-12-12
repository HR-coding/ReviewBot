"""Find the repo docs that matter for a pull request.

One query per reviewed file, built from the diff alone (no extra requests):
    the file path
    the symbols it touches: function context from the hunk headers
        (`@@ -3,7 +3,7 @@ def moving_average(…)`) and names from added
        def / class / function / func / import lines
    the added lines themselves
cut to MAX_QUERY_CHARS at a line boundary, because bge-small reads only its
first 512 tokens. A file with no added lines (pure deletion) gets no query.

Results from all queries are merged (each chunk once, at its best score),
ordered by score, and cut by a similarity threshold, a count and a character
budget. No result at all is a valid answer: a SQL-only change in a repo whose
docs say nothing about SQL should bring nothing into the prompt.
"""

import asyncio
import re
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import Literal

from reviewer.diff.parser import FileDiff
from reviewer.rag.index import DocHit, DocIndex
from reviewer.rag.reranker import Reranker

MAX_QUERY_CHARS = 1500
# A starting point for bge-small cosine similarity; the retrieval eval tunes it.
DEFAULT_THRESHOLD = 0.6
MAX_RESULTS = 5
MAX_RESULT_CHARS = 6000
CANDIDATES_PER_QUERY = 10
RERANK_CANDIDATES = 20
# RRF scores only reflect rank: on the eval no cut removed noise without losing hits.
DEFAULT_FUSED_THRESHOLD = 0.0
DEFAULT_RERANK_THRESHOLD = 0.5

# Definitions and imports, in the languages a reviewer meets most. Each group 1 is a name.
SYMBOL_PATTERNS = tuple(
    re.compile(p)
    for p in (
        r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)",  # Python
        r"^\s*class\s+([A-Za-z_]\w*)",  # Python, JS/TS, Java …
        r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\*?\s+([A-Za-z_$][\w$]*)",  # JS/TS
        r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)",  # Go
        r"^\s*from\s+([\w.]+)\s+import\b",  # Python
        r"^\s*import\s+([\w.]+)",  # Python, Java, Go (single)
    )
)


@dataclass(frozen=True, slots=True)
class RetrievalSettings:
    threshold: float = DEFAULT_THRESHOLD  # cosine cut-off, used when there is no reranker
    max_results: int = MAX_RESULTS
    max_chars: int = MAX_RESULT_CHARS
    candidates_per_query: int = CANDIDATES_PER_QUERY
    query_prefix: str = ""  # put before each query for the vector search only (e.g. bge's instruction)
    hybrid: bool = True  # fuse keyword (BM25) and vector rankings with RRF (best on the eval)
    fused_threshold: float = DEFAULT_FUSED_THRESHOLD  # cut-off on the RRF score, used when hybrid
    rerank_candidates: int = RERANK_CANDIDATES  # vector hits per query the reranker re-scores
    rerank_threshold: float = DEFAULT_RERANK_THRESHOLD  # reranker cut-off (its own scale, 0–1)
    # Build queries from source files only (test files are still reviewed); a PR
    # that only touches tests queries its tests. Test-file queries mostly found
    # testing docs whatever the change was (better on the eval).
    skip_test_files: bool = True
    # Where the file path goes: both searches, the vector search only, or neither.
    # Paths match the README/layout sections that list them.
    path_in_query: Literal["both", "dense", "none"] = "both"


DEFAULT_RETRIEVAL_SETTINGS = RetrievalSettings()


def with_limit(settings: RetrievalSettings, limit: int) -> RetrievalSettings:
    """`settings` returning up to `limit` sections, with a character budget to match
    (more than the default limit means candidates for someone else to choose from)."""
    return replace(
        settings,
        max_results=limit,
        candidates_per_query=max(settings.candidates_per_query, limit),
        max_chars=max(settings.max_chars, settings.max_chars * limit // settings.max_results),
    )


def symbols(file: FileDiff) -> list[str]:
    """Names the change touches, in first-seen order, without repeats."""
    lines = [hunk.section for hunk in file.hunks]
    lines += [line.content for hunk in file.hunks for line in hunk.lines if line.kind == "add"]
    found: dict[str, None] = {}
    for line in lines:
        for pattern in SYMBOL_PATTERNS:
            if match := pattern.match(line):
                found.setdefault(match.group(1), None)
    return list(found)


TEST_DIRS = frozenset({"test", "tests", "__tests__", "spec", "specs"})


def is_test_path(path: str) -> bool:
    """Test code by the usual conventions: a test directory or a test file name."""
    p = PurePosixPath(path)
    name = p.name
    return (
        any(part in TEST_DIRS for part in p.parts[:-1])
        or name == "conftest.py"
        or (name.startswith("test_") and name.endswith(".py"))
        or name.endswith(("_test.py", "_test.go"))
        or any(f".{kind}." in name for kind in ("test", "spec"))
    )


def file_query(file: FileDiff, *, max_chars: int = MAX_QUERY_CHARS, include_path: bool = True) -> str | None:
    """The search text for one changed file, or None if nothing was added."""
    added = [line.content for hunk in file.hunks for line in hunk.lines if line.kind == "add" and line.content.strip()]
    if not added:
        return None
    head = [file.path] if include_path else []
    if names := symbols(file):
        head.append("Symbols: " + ", ".join(names))
    query = "\n".join(head)
    for line in added:
        if len(query) + 1 + len(line) > max_chars:
            break
        query = f"{query}\n{line}" if query else line
    return query[:max_chars]  # only bites if the path and symbols alone are too long


async def find_docs(
    index: DocIndex,
    repo: str,
    files: list[FileDiff],
    *,
    limits: RetrievalSettings = DEFAULT_RETRIEVAL_SETTINGS,
    reranker: Reranker | None = None,
) -> list[DocHit]:
    """The repo doc chunks most relevant to `files`, best first, within the limits.

    Without a reranker: the vector search's hits over the cosine threshold.
    With one: the vector search's top `rerank_candidates` per query (no cosine
    cut), re-scored by the reranker against that query and cut at `rerank_threshold`.
    Either way the per-query results are then merged and capped by `select`.
    """
    queried = [f for f in files if file_query(f) is not None]
    if limits.skip_test_files:
        queried = [f for f in queried if not is_test_path(f.path)] or queried
    queries = [q for f in queried if (q := file_query(f, include_path=limits.path_in_query != "none")) is not None]
    keyword_queries = None
    if limits.path_in_query == "dense":
        keyword_queries = [q for f in queried if (q := file_query(f, include_path=False)) is not None]
    common = {"query_prefix": limits.query_prefix, "hybrid": limits.hybrid, "keyword_queries": keyword_queries}
    if reranker is None:
        threshold = limits.fused_threshold if limits.hybrid else limits.threshold
        results = await index.search(
            repo, queries, limit=limits.candidates_per_query, score_threshold=threshold, **common
        )
    else:
        candidates = await index.search(repo, queries, limit=limits.rerank_candidates, score_threshold=None, **common)
        results = [
            await rerank(reranker, query, hits, threshold=limits.rerank_threshold)
            for query, hits in zip(queries, candidates, strict=True)
        ]
    return select(results, max_results=limits.max_results, max_chars=limits.max_chars)


async def rerank(reranker: Reranker, query: str, hits: list[DocHit], *, threshold: float) -> list[DocHit]:
    """`hits` re-scored against `query` (the reranker reads where the text comes from, then the text)."""
    if not hits:
        return []
    passages = [f"{hit.heading_path}\n\n{hit.text}" for hit in hits]
    scores = await asyncio.to_thread(reranker.score, query, passages)
    rescored = [replace(hit, score=score) for hit, score in zip(hits, scores, strict=True)]
    return sorted((hit for hit in rescored if hit.score >= threshold), key=lambda h: -h.score)


def select(results: list[list[DocHit]], *, max_results: int, max_chars: int) -> list[DocHit]:
    """Merge per-query results: each chunk once at its best score, best first, within count and size."""
    best: dict[str, DocHit] = {}
    for hits in results:
        for hit in hits:
            if hit.id not in best or hit.score > best[hit.id].score:
                best[hit.id] = hit
    chosen: list[DocHit] = []
    used = 0
    for hit in sorted(best.values(), key=lambda h: (-h.score, h.path, h.start_line)):
        if len(chosen) == max_results:
            break
        if used + len(hit.text) > max_chars:
            continue  # a smaller, lower-scored chunk may still fit
        chosen.append(hit)
        used += len(hit.text)
    return chosen
