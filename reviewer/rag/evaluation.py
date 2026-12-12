"""Measure retrieval against labelled cases: which doc sections a diff should bring up.

A truth file (TOML) lists cases. Each has a diff (a file, or a PR number for the
live run) and two lists of section heading paths ("path > H1 > H2"):
    expected    the sections retrieval should find
    acceptable  related sections: finding them is fine, but not required
Anything else retrieved is noise.

Per case:
    recall          share of `expected` that was retrieved (only if something is expected)
    reciprocal rank 1 / rank of the first expected section (0 if none was found)
    precision       share of the retrieved sections that are expected or acceptable
    noise           retrieved sections that are neither
Over all cases: the means of those, and for the cases that expect nothing, the
share that came back without noise (the "SQL diff retrieves only SQL" check,
turned around: an unrelated diff should bring nothing).

The diff goes through the same steps as a review: parse, drop skipped files,
retrieve with the production limits.
"""

import asyncio
import tomllib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from reviewer.diff.filters import filter_files
from reviewer.diff.parser import parse_diff
from reviewer.rag.embedder import BGE_QUERY_INSTRUCTION
from reviewer.rag.index import DocHit, DocIndex
from reviewer.rag.reranker import Reranker
from reviewer.rag.retrieve import DEFAULT_RETRIEVAL_SETTINGS, RetrievalSettings, find_docs, with_limit

@dataclass(frozen=True, slots=True)
class Variant:
    """One retrieval configuration the eval compares."""

    scoring: str  # "dense" (cosine), "hybrid" (RRF of keyword + vector) or "rerank" (cross-encoder)
    prefix: bool = False  # bge's query instruction before each vector query
    skip_test_files: bool = False  # queries from source files only
    path_in_query: Literal["both", "dense", "none"] = "both"
    llm_pick: bool = False  # retrieve PICK_CANDIDATES, then the model keeps those that apply


# Chooses among retrieved sections for a diff (the host's pick_docs, injected so
# this module doesn't depend on the LLM code).
PickFn = Callable[[str, list[DocHit]], Awaitable[list[DocHit]]]
PICK_CANDIDATES = 20


def paced(pick: PickFn, interval: float) -> PickFn:
    """`pick`, waiting so that calls start at least `interval` seconds apart (API rate limits)."""
    last = [-interval]

    async def wrapper(diff: str, candidates: list[DocHit]) -> list[DocHit]:
        loop = asyncio.get_running_loop()
        wait = last[0] + interval - loop.time()
        if wait > 0:
            await asyncio.sleep(wait)
        last[0] = loop.time()
        return await pick(diff, candidates)

    return wrapper


# The configurations the eval compares (no free parameter sweep).
VARIANTS: dict[str, Variant] = {
    "baseline": Variant("dense"),
    "prefix": Variant("dense", prefix=True),
    "hybrid": Variant("hybrid"),
    "prefix+hybrid": Variant("hybrid", prefix=True),
    "hybrid src-only": Variant("hybrid", skip_test_files=True),
    "hybrid no-path": Variant("hybrid", path_in_query="none"),
    "hybrid path-dense": Variant("hybrid", path_in_query="dense"),
    "hybrid src-only no-path": Variant("hybrid", skip_test_files=True, path_in_query="none"),
    "hybrid src-only path-dense": Variant("hybrid", skip_test_files=True, path_in_query="dense"),
    "hybrid src-only + llm pick": Variant("hybrid", skip_test_files=True, llm_pick=True),
    "hybrid + llm pick": Variant("hybrid", llm_pick=True),
    "rerank": Variant("rerank"),
    "prefix+rerank": Variant("rerank", prefix=True),
}
# Cut-offs shown per scoring, to pick the production one from. Each scoring has
# its own scale: cosine similarity, RRF score (at most 2/60 with k=60), reranker 0–1.
CUTOFFS: dict[str, tuple[float, ...]] = {
    "dense": (0.6, 0.65, 0.7, 0.72, 0.74, 0.76, 0.78, 0.8),
    "hybrid": (0.0, 0.016, 0.02, 0.025, 0.028, 0.03, 0.032),
    "rerank": (0.0, 0.02, 0.05, 0.1, 0.2, 0.5),
}


@dataclass(frozen=True, slots=True)
class EvalCase:
    name: str
    expected: tuple[str, ...]
    acceptable: tuple[str, ...] = ()
    diff_file: Path | None = None  # offline: a saved diff
    pr: int | None = None  # live: the sandbox PR it came from


@dataclass(frozen=True, slots=True)
class CaseResult:
    case: EvalCase
    retrieved: tuple[str, ...]  # heading paths, best first
    scores: tuple[float, ...] = field(default=())

    @property
    def found(self) -> tuple[str, ...]:
        return tuple(path for path in self.case.expected if path in self.retrieved)

    @property
    def noise(self) -> tuple[str, ...]:
        relevant = set(self.case.expected) | set(self.case.acceptable)
        return tuple(path for path in self.retrieved if path not in relevant)

    @property
    def recall(self) -> float | None:
        if not self.case.expected:
            return None
        return len(self.found) / len(self.case.expected)

    @property
    def reciprocal_rank(self) -> float | None:
        if not self.case.expected:
            return None
        for rank, path in enumerate(self.retrieved, start=1):
            if path in self.case.expected:
                return 1 / rank
        return 0.0

    @property
    def precision(self) -> float | None:
        if not self.retrieved:
            return None
        return (len(self.retrieved) - len(self.noise)) / len(self.retrieved)


@dataclass(frozen=True, slots=True)
class Summary:
    cases: int
    recall: float | None  # mean over cases that expect something
    mrr: float | None
    precision: float | None  # mean over cases that retrieved something
    clean_negatives: float | None  # share of expect-nothing cases with no noise


def load_cases(truth_file: Path) -> list[EvalCase]:
    """Read the cases. Diff paths are relative to the truth file's folder."""
    data = tomllib.loads(truth_file.read_text(encoding="utf-8"))
    cases = []
    for raw in data.get("case", []):
        diff = raw.get("diff")
        cases.append(
            EvalCase(
                name=raw["name"],
                expected=tuple(raw.get("expected", [])),
                acceptable=tuple(raw.get("acceptable", [])),
                diff_file=truth_file.parent / diff if diff else None,
                pr=raw.get("pr"),
            )
        )
    return cases


async def run_cases(
    index: DocIndex,
    repo: str,
    cases: list[EvalCase],
    get_diff: Callable[[EvalCase], Awaitable[str]],
    *,
    limits: RetrievalSettings = DEFAULT_RETRIEVAL_SETTINGS,
    reranker: Reranker | None = None,
    pick: PickFn | None = None,
) -> list[CaseResult]:
    """Retrieve for every case, as a review would: parse, drop skipped files, find docs
    (with `pick`: PICK_CANDIDATES of them, then let it choose, as the host does)."""
    results = []
    for case in cases:
        kept, _ = filter_files(parse_diff(diff := await get_diff(case)))
        if pick is None:
            hits = await find_docs(index, repo, kept, limits=limits, reranker=reranker)
        else:
            candidates = await find_docs(index, repo, kept, limits=with_limit(limits, PICK_CANDIDATES), reranker=reranker)
            reviewed = "".join(f.raw for f in kept)
            hits = await pick(reviewed, candidates) if reviewed.strip() else []
        results.append(CaseResult(case, tuple(h.heading_path for h in hits), tuple(h.score for h in hits)))
    return results


def variant_settings(name: str, base: RetrievalSettings = DEFAULT_RETRIEVAL_SETTINGS) -> tuple[RetrievalSettings, bool]:
    """(settings, use the reranker?) for a variant, with NO cut-off, so `cut_at`
    can show any cut-off afterwards without running again."""
    variant = VARIANTS[name]
    settings = replace(
        base,
        query_prefix=BGE_QUERY_INSTRUCTION if variant.prefix else "",
        hybrid=variant.scoring == "hybrid",
        skip_test_files=variant.skip_test_files,
        path_in_query=variant.path_in_query,
        threshold=-1.0,  # cosine is never below -1
        fused_threshold=0.0,
        rerank_threshold=0.0,
    )
    return settings, variant.scoring == "rerank"


def production_cutoff(name: str, base: RetrievalSettings = DEFAULT_RETRIEVAL_SETTINGS) -> float:
    """The cut-off the given settings would apply for this variant's scoring."""
    scoring = VARIANTS[name].scoring
    return {"dense": base.threshold, "hybrid": base.fused_threshold, "rerank": base.rerank_threshold}[scoring]


def cut_at(results: list[CaseResult], threshold: float) -> list[CaseResult]:
    """The results as if retrieval had dropped everything scoring under `threshold`.

    Exact for count caps (hits are best first); the character budget could have let
    a lower chunk in after a dropped one, which this can't see.
    """
    cut = []
    for result in results:
        kept = [(p, s) for p, s in zip(result.retrieved, result.scores, strict=True) if s >= threshold]
        cut.append(CaseResult(result.case, tuple(p for p, _ in kept), tuple(s for _, s in kept)))
    return cut


def compare_table(rows: dict[str, Summary]) -> str:
    """One line per configuration: the summary metrics side by side."""
    width = max(len(name) for name in rows)
    lines = [f"{'configuration'.ljust(width)}  recall@5   MRR  precision  clean negatives"]
    for name, summary in rows.items():
        lines.append(
            f"{name.ljust(width)}  {_pct(summary.recall):>8}  {_num(summary.mrr):>4}  "
            f"{_pct(summary.precision):>9}  {_pct(summary.clean_negatives):>15}"
        )
    return "\n".join(lines)


def summarize(results: list[CaseResult]) -> Summary:
    recalls = [r.recall for r in results if r.recall is not None]
    ranks = [r.reciprocal_rank for r in results if r.reciprocal_rank is not None]
    precisions = [r.precision for r in results if r.precision is not None]
    negatives = [r for r in results if not r.case.expected]
    return Summary(
        cases=len(results),
        recall=_mean(recalls),
        mrr=_mean(ranks),
        precision=_mean(precisions),
        clean_negatives=_mean([float(not r.noise) for r in negatives]),
    )


def format_report(results: list[CaseResult], summary: Summary) -> str:
    lines = []
    for result in results:
        expected = len(result.case.expected)
        status = f"found {len(result.found)}/{expected}" if expected else "expects nothing"
        lines.append(f"{result.case.name}: {status}, {len(result.retrieved)} retrieved, {len(result.noise)} noise")
        for path, score in zip(result.retrieved, result.scores, strict=False):
            mark = "+" if path in result.case.expected else ("~" if path not in result.noise else "-")
            lines.append(f"    {mark} {score:.3f}  {path}")
        for path in result.case.expected:
            if path not in result.retrieved:
                lines.append(f"    ! missed     {path}")
    lines.append("")
    lines.append(
        f"{summary.cases} cases | recall@5 {_pct(summary.recall)} | MRR {_num(summary.mrr)} | "
        f"precision {_pct(summary.precision)} | clean negatives {_pct(summary.clean_negatives)}"
    )
    lines.append("legend: + expected  ~ acceptable  - noise  ! expected but not retrieved")
    return "\n".join(lines)


def to_json(results: list[CaseResult], summary: Summary) -> dict:
    return {
        "summary": {
            "cases": summary.cases,
            "recall_at_5": summary.recall,
            "mrr": summary.mrr,
            "precision": summary.precision,
            "clean_negatives": summary.clean_negatives,
        },
        "cases": [
            {
                "name": r.case.name,
                "retrieved": [{"section": p, "score": s} for p, s in zip(r.retrieved, r.scores, strict=False)],
                "found": list(r.found),
                "missed": [p for p in r.case.expected if p not in r.retrieved],
                "noise": list(r.noise),
            }
            for r in results
        ],
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


async def run_variants(
    index: DocIndex,
    repo: str,
    cases: list[EvalCase],
    get_diff: Callable[[EvalCase], Awaitable[str]],
    names: list[str],
    make_reranker: Callable[[], Reranker],
    pick: PickFn | None = None,
) -> dict[str, list[CaseResult]]:
    """Every case under every named variant. The reranker is made once, only if a variant needs it."""
    reranker: Reranker | None = None
    raw: dict[str, list[CaseResult]] = {}
    for name in names:
        settings, use_reranker = variant_settings(name)
        if use_reranker and reranker is None:
            reranker = make_reranker()
        if VARIANTS[name].llm_pick and pick is None:
            raise ValueError(f"variant {name!r} needs a pick function")
        raw[name] = await run_cases(
            index,
            repo,
            cases,
            get_diff,
            limits=settings,
            reranker=reranker if use_reranker else None,
            pick=pick if VARIANTS[name].llm_pick else None,
        )
    return raw


def report_variants(raw: dict[str, list[CaseResult]]) -> tuple[str, dict]:
    """Text report and JSON for the variants run by `run_variants`.

    Each variant is shown at the production cut-off for its scoring, then at
    every value in CUTOFFS for that scoring. With one variant, the per-case
    detail (at the production cut-off) is included too.
    """
    final: dict[str, list[CaseResult]] = {}
    rows: dict[str, Summary] = {}
    for name, results in raw.items():
        cutoff = production_cutoff(name)
        final[name] = cut_at(results, cutoff)
        rows[f"{name} (cut {cutoff:g})"] = summarize(final[name])
    for name, results in raw.items():
        for cutoff in CUTOFFS[VARIANTS[name].scoring]:
            rows[f"  {name} cut {cutoff:g}"] = summarize(cut_at(results, cutoff))

    parts = []
    if len(final) == 1:
        (only,) = final.values()
        parts.append(format_report(only, summarize(only)))
        parts.append("")
    parts.append(compare_table(rows))
    data = {name: to_json(results, summarize(results)) for name, results in final.items()}
    return "\n".join(parts), {"variants": data}
