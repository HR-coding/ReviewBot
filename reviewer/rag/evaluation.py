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

import tomllib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from reviewer.diff.filters import filter_files
from reviewer.diff.parser import parse_diff
from reviewer.rag.index import DocIndex
from reviewer.rag.retrieve import DEFAULT_RETRIEVAL_LIMITS, RetrievalLimits, find_docs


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
    limits: RetrievalLimits = DEFAULT_RETRIEVAL_LIMITS,
) -> list[CaseResult]:
    """Retrieve for every case, as a review would: parse, drop skipped files, find docs."""
    results = []
    for case in cases:
        kept, _ = filter_files(parse_diff(await get_diff(case)))
        hits = await find_docs(index, repo, kept, limits=limits)
        results.append(CaseResult(case, tuple(h.heading_path for h in hits), tuple(h.score for h in hits)))
    return results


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
