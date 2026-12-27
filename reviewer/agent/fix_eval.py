"""Score reviews of real past bugs: cases made from bug-fix commits in open-source repos.

A bug case is a fix commit turned around: the diff goes from the fixed code
(base = the fix commit) back to the buggy code (head = its parent), so it reads
like a pull request that brings the bug in. Only the fix's source files are in
it; its test changes are left out (deleting the regression test would give the
bug away). A clean case is the fix itself (base = parent, head = fix): correct
code for that bug, so a finding saying the bug is there is wrong.

Where the bug is: the lines the case diff adds, per hunk; for a hunk that only
deletes (the fix had added a check), the line where the deleted code stood.

A finding catches the bug when it is in the bug's file within SLACK lines of
where the bug is, AND a judge (an LLM, injected) agrees it describes the same
defect. Location alone over-counts: any comment near the bug would match.
The judge is stricter than a person, so its verdicts can be overruled by hand
(apply_hand_verdicts).
"""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from statistics import median
from typing import Literal

from reviewer.agent.evaluation import Finding, PostedReview, parse_findings
from reviewer.agent.usage import TokenUsage
from reviewer.diff.parser import parse_diff

SLACK = 3
Kind = Literal["bug", "clean"]
Span = tuple[int, int]


@dataclass(frozen=True, slots=True)
class FixCase:
    id: str
    repo: str
    group: str  # python | go | js/ts
    kind: Kind
    base: str  # the commit the case diff starts from
    head: str  # the commit reviewed
    fix_sha: str
    files: tuple[str, ...]
    category: str
    bug: str  # what is wrong in the buggy code (checked by a person)
    message: str = ""

    def to_json(self) -> dict:
        return {**asdict(self), "files": list(self.files)}

    @classmethod
    def from_json(cls, data: dict) -> "FixCase":
        return cls(**{**data, "files": tuple(data["files"])})


def load_cases(path: Path) -> list[FixCase]:
    return [FixCase.from_json(json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def bug_spans(diff: str) -> dict[str, list[Span]]:
    """Where the diff puts its changes on the head side: per file, one (first, last) line range per hunk."""
    spans: dict[str, list[Span]] = defaultdict(list)
    for file in parse_diff(diff):
        for hunk in file.hunks:
            added = [line.new_line for line in hunk.lines if line.kind == "add" and line.new_line is not None]
            if added:
                spans[file.path].append((min(added), max(added)))
                continue
            # Only deletions: the code stood between the head lines around the first deleted one.
            before = after = None
            for line in hunk.lines:
                if line.kind == "context" and line.new_line is not None:
                    before = line.new_line
                elif line.kind == "del":
                    after = before + 1 if before is not None else hunk.new_start
                    break
            if after is not None:
                spans[file.path].append((max(after - 1, 1), after))
    return dict(spans)


def is_near(finding: Finding, spans: dict[str, list[Span]], slack: int = SLACK) -> bool:
    if finding.line is None:
        return False
    return any(first - slack <= finding.line <= last + slack for first, last in spans.get(finding.path, ()))


# The judge: does this finding describe this case's bug? (True = yes)
JudgeFn = Callable[[FixCase, Finding], Awaitable[bool]]


class JudgeCache:
    """Judge verdicts on disk, so scoring again costs no calls."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._verdicts: dict[str, bool] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                entry = json.loads(line)
                self._verdicts[entry["key"]] = entry["same_bug"]

    @staticmethod
    def key(case: FixCase, finding: Finding) -> str:
        text = f"{case.id}\x00{finding.path}\x00{finding.line}\x00{finding.text}"
        return hashlib.sha256(text.encode()).hexdigest()

    def wrap(self, judge: JudgeFn) -> JudgeFn:
        async def cached(case: FixCase, finding: Finding) -> bool:
            key = self.key(case, finding)
            if key not in self._verdicts:
                self._verdicts[key] = await judge(case, finding)
                with self.path.open("a") as out:
                    out.write(json.dumps({"key": key, "same_bug": self._verdicts[key]}) + "\n")
            return self._verdicts[key]

        return cached


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One review of one case, as the runner saved it."""

    case_id: str
    run: int
    review: PostedReview | None  # None: the review failed
    seconds: float = 0.0
    error: str = ""
    usage: TokenUsage | None = None  # None: recorded before token tracking existed

    def to_json(self) -> dict:
        return {
            "case_id": self.case_id,
            "run": self.run,
            "review": self.review.to_json() if self.review else None,
            "seconds": self.seconds,
            "error": self.error,
            "usage": self.usage.to_json() if self.usage else None,
        }

    @classmethod
    def from_json(cls, data: dict) -> "RunRecord":
        review = PostedReview.from_json(data["review"]) if data.get("review") else None
        usage = TokenUsage.from_json(data["usage"]) if data.get("usage") else None
        return cls(data["case_id"], data["run"], review, data.get("seconds", 0.0), data.get("error", ""), usage)


@dataclass(frozen=True, slots=True)
class CaseScore:
    case: FixCase
    run: int
    ok: bool  # the review ran
    findings: int = 0
    near: int = 0  # findings within SLACK lines of the bug
    hit: bool = False  # bug case: the bug was caught; clean case: a finding says the fixed bug is there
    severity: str = ""  # of the finding that hit
    seconds: float = 0.0


async def score_run(case: FixCase, record: RunRecord, case_diff: str, judge: JudgeFn) -> CaseScore:
    if record.review is None:
        return CaseScore(case, record.run, ok=False, seconds=record.seconds)
    findings = parse_findings(record.review)
    spans = bug_spans(case_diff)
    near = [f for f in findings if is_near(f, spans)]
    for finding in near:
        if await judge(case, finding):
            return CaseScore(case, record.run, True, len(findings), len(near), True, finding.section, record.seconds)
    return CaseScore(case, record.run, True, len(findings), len(near), False, "", record.seconds)


def load_hand_verdicts(path: Path) -> dict[tuple[str, int], bool]:
    """Verdicts a person gave, one per review: tab-separated case id, run, y or n; # starts a comment."""
    verdicts: dict[tuple[str, int], bool] = {}
    if not path.exists():
        return verdicts
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip() or line.startswith("#"):
            continue
        case_id, run, answer = line.split("\t")[:3]
        if answer not in ("y", "n"):
            raise ValueError(f"{path}:{number}: same_bug must be y or n, not {answer!r}")
        verdicts[(case_id, int(run))] = answer == "y"
    return verdicts


def apply_hand_verdicts(scores: Iterable[CaseScore], verdicts: dict[tuple[str, int], bool]) -> list[CaseScore]:
    """The scores with a person's verdict in place of the judge's, where there is one."""
    out = []
    for s in scores:
        verdict = verdicts.get((s.case.id, s.run))
        if verdict is None or verdict == s.hit or not s.ok:
            out.append(s)
        else:
            out.append(replace(s, hit=verdict, severity=s.severity if verdict else ""))
    return out


@dataclass
class Rate:
    hits: int = 0
    total: int = 0

    def add(self, hit: bool) -> None:
        self.hits += hit
        self.total += 1

    def __str__(self) -> str:
        return f"{self.hits}/{self.total} ({self.hits / self.total:.0%})" if self.total else "-"


@dataclass
class Summary:
    runs: int
    recall: dict[str, Rate] = field(default_factory=dict)  # per group and "all", over every run of every bug case
    recall_by_category: dict[str, Rate] = field(default_factory=dict)
    caught_any_run: Rate = field(default_factory=Rate)  # bug cases caught in at least one run
    caught_every_run: Rate = field(default_factory=Rate)
    clean_silent: Rate = field(default_factory=Rate)  # clean runs with no finding at all
    clean_reflagged: Rate = field(default_factory=Rate)  # clean runs that call the fixed bug still there
    findings_per_bug_review: float = 0.0
    findings_per_clean_review: float = 0.0
    severity_of_hits: Counter[str] = field(default_factory=Counter)
    failed: int = 0
    reviews: int = 0
    median_seconds: float = 0.0


def summarize(scores: Iterable[CaseScore]) -> Summary:
    scores = list(scores)
    runs = max((s.run for s in scores), default=0) + 1
    summary = Summary(runs=runs)
    by_case: dict[str, list[CaseScore]] = defaultdict(list)
    bug_findings, clean_findings, seconds = [], [], []
    for s in scores:
        summary.reviews += 1
        if not s.ok:
            summary.failed += 1
            continue
        seconds.append(s.seconds)
        by_case[s.case.id].append(s)
        if s.case.kind == "bug":
            for key in ("all", s.case.group):
                summary.recall.setdefault(key, Rate()).add(s.hit)
            for key in (s.case.category, f"{s.case.group} {s.case.category}"):
                summary.recall_by_category.setdefault(key, Rate()).add(s.hit)
            bug_findings.append(s.findings)
            if s.hit:
                summary.severity_of_hits[s.severity or "?"] += 1
        else:
            summary.clean_silent.add(s.findings == 0)
            summary.clean_reflagged.add(s.hit)
            clean_findings.append(s.findings)
    for case_scores in by_case.values():
        if case_scores[0].case.kind == "bug":
            summary.caught_any_run.add(any(s.hit for s in case_scores))
            summary.caught_every_run.add(all(s.hit for s in case_scores))
    summary.findings_per_bug_review = sum(bug_findings) / len(bug_findings) if bug_findings else 0.0
    summary.findings_per_clean_review = sum(clean_findings) / len(clean_findings) if clean_findings else 0.0
    summary.median_seconds = median(seconds) if seconds else 0.0
    return summary


def format_summary(summary: Summary) -> str:
    lines = [
        f"{summary.reviews} reviews ({summary.failed} failed), {summary.runs} runs per case, median {summary.median_seconds:.1f}s",
        "",
        "bugs caught (all runs of all bug cases):",
    ]
    for key in ["all", *sorted(k for k in summary.recall if k != "all")]:
        lines.append(f"  {key:<12} {summary.recall[key]}")
    lines.append(f"bug cases caught in at least one run: {summary.caught_any_run} | in every run: {summary.caught_every_run}")
    lines += ["", "by category:"]
    for key in sorted(k for k in summary.recall_by_category if " " not in k):
        per_group = "  ".join(
            f"{k.split(' ', 1)[0]} {summary.recall_by_category[k]}"
            for k in sorted(summary.recall_by_category)
            if k.endswith(f" {key}")
        )
        lines.append(f"  {key:<15} {summary.recall_by_category[key]!s:<14} {per_group}")
    lines += [
        "",
        f"clean cases (the fix itself): no findings {summary.clean_silent} | says the fixed bug is there {summary.clean_reflagged}",
        f"findings per review: bug cases {summary.findings_per_bug_review:.1f}, clean cases {summary.findings_per_clean_review:.1f}",
        "severity of caught bugs: " + ", ".join(f"{k} {v}" for k, v in summary.severity_of_hits.most_common()),
    ]
    return "\n".join(lines)


def summary_to_json(summary: Summary) -> dict:
    return {
        "runs": summary.runs,
        "reviews": summary.reviews,
        "failed": summary.failed,
        "median_seconds": summary.median_seconds,
        "recall": {k: [v.hits, v.total] for k, v in summary.recall.items()},
        "recall_by_category": {k: [v.hits, v.total] for k, v in summary.recall_by_category.items()},
        "caught_any_run": [summary.caught_any_run.hits, summary.caught_any_run.total],
        "caught_every_run": [summary.caught_every_run.hits, summary.caught_every_run.total],
        "clean_silent": [summary.clean_silent.hits, summary.clean_silent.total],
        "clean_reflagged": [summary.clean_reflagged.hits, summary.clean_reflagged.total],
        "findings_per_bug_review": summary.findings_per_bug_review,
        "findings_per_clean_review": summary.findings_per_clean_review,
        "severity_of_hits": dict(summary.severity_of_hits),
    }


@dataclass(frozen=True, slots=True)
class UsageStats:
    """Tokens and cost per review, over the reviews that recorded them."""

    reviews: int
    mean_calls: float
    mean_tokens: float
    median_tokens: float
    p95_tokens: float
    mean_cost: float
    median_cost: float
    p95_cost: float
    max_cost: float
    total_cost: float


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]


def usage_stats(records: Iterable[RunRecord]) -> UsageStats | None:
    """None when no record has usage (all were made before tracking)."""
    usages = [r.usage for r in records if r.usage is not None and not r.error]
    if not usages:
        return None
    tokens = [float(u.total_tokens) for u in usages]
    costs = [u.cost_usd() for u in usages]
    return UsageStats(
        reviews=len(usages),
        mean_calls=sum(u.calls for u in usages) / len(usages),
        mean_tokens=sum(tokens) / len(tokens),
        median_tokens=median(tokens),
        p95_tokens=_p95(tokens),
        mean_cost=sum(costs) / len(costs),
        median_cost=median(costs),
        p95_cost=_p95(costs),
        max_cost=max(costs),
        total_cost=sum(costs),
    )


def format_usage(label: str, stats: UsageStats | None) -> str:
    if stats is None:
        return f"  {label:<8} no token counts recorded"
    return (
        f"  {label:<8} {stats.reviews} reviews, {stats.mean_calls:.1f} calls; tokens mean {stats.mean_tokens:,.0f}"
        f" median {stats.median_tokens:,.0f} p95 {stats.p95_tokens:,.0f}; cost mean ${stats.mean_cost:.4f}"
        f" median ${stats.median_cost:.4f} p95 ${stats.p95_cost:.4f} max ${stats.max_cost:.4f} (total ${stats.total_cost:.2f})"
    )
