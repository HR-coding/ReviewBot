"""Check the model's findings against the diff before anything is posted.

GitHub refuses a whole review (422) if one inline comment points at a line the
diff doesn't show, so every finding is checked here first. What the model can
fix is described in `problems` and sent back to it (at most MAX_CORRECTIONS
times); what it can't, or still gets wrong, is handled by host code:

    path not a reviewed file           problem; dropped if it stays
    line outside the diff              no problem: goes to the summary instead
    same path + line + category twice  problem; the repeat is dropped if it stays
    repeats an earlier open finding    problem; the repeat is dropped if it stays
    more than MAX_INLINE inline        the most severe are kept, the rest counted
    verified_by_check with no failed   corrected to False (the host knows which
      check in this review               checks ran)
    unknown id in fixed_previous       ignored
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

from reviewer.agent.schemas import SEVERITY_ORDER, Finding, OpenFinding, ReviewResult
from reviewer.diff.parser import FileDiff

MAX_INLINE = 10
MAX_CORRECTIONS = 2


@dataclass
class Validated:
    inline: list[Finding] = field(default_factory=list)  # posted on their line
    summary: list[Finding] = field(default_factory=list)  # on a reviewed file, but outside the diff
    fixed_previous: list[int] = field(default_factory=list)  # ids of earlier findings now fixed
    problems: list[str] = field(default_factory=list)  # what the model should correct
    over_cap: int = 0  # inline findings left out because of MAX_INLINE


def validate(
    result: ReviewResult,
    files: list[FileDiff],
    *,
    previous: Sequence[OpenFinding] = (),
    any_check_failed: bool = False,
) -> Validated:
    """Sort the findings into inline / summary / dropped, and say what the model got wrong."""
    by_path = {f.path: f for f in files if f.path}
    commentable = {path: f.commentable_lines() for path, f in by_path.items()}
    earlier = {(p.path, p.line, p.category): p.id for p in previous}
    out = Validated()
    seen: dict[tuple[str, int, str], int] = {}

    for number, finding in enumerate(result.findings, start=1):
        label = f"finding {number} ({finding.title!r})"
        if not any_check_failed and finding.verified_by_check:
            finding = finding.model_copy(update={"verified_by_check": False})
        if finding.path not in by_path:
            out.problems.append(f"{label}: {finding.path!r} is not a file in this diff")
            continue
        key = (finding.path, finding.line, finding.category)
        if key in seen:
            out.problems.append(f"{label} repeats finding {seen[key]}: report each problem once")
            continue
        if key in earlier:
            out.problems.append(f"{label} repeats earlier finding id {earlier[key]}: don't report it again")
            continue
        seen[key] = number
        if finding.line in commentable[finding.path]:
            out.inline.append(finding)
        else:
            out.summary.append(finding)

    out.inline.sort(key=lambda f: SEVERITY_ORDER[f.severity])  # stable: the model's order within a severity
    if len(out.inline) > MAX_INLINE:
        out.over_cap = len(out.inline) - MAX_INLINE
        out.inline = out.inline[:MAX_INLINE]
    known = {p.id for p in previous}
    out.fixed_previous = [i for i in dict.fromkeys(result.fixed_previous) if i in known]
    return out
