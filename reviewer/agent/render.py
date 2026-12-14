"""Turn validated findings into the Markdown that is posted: inline comments and the review's summary.

The model only supplies data; every heading, emoji and list here is written by
host code. Text the model wrote (titles, explanations, fixes) came from reading
untrusted input, so an "@name" in it is broken up to never ping anyone, and
paths and section names go inside code spans.
"""

import re
from collections import Counter

from reviewer.agent.mcp_host import CheckRecord, checks_section
from reviewer.agent.schemas import Finding, OpenFinding
from reviewer.diff.filters import SkippedFile
from reviewer.diff.parser import FileDiff

SEVERITY_LABEL = {"critical": "🔴 Critical", "warning": "🟠 Warning", "suggestion": "🟡 Suggestion"}
_MENTION = re.compile(r"@(?=[A-Za-z0-9])")


def comment_body(finding: Finding) -> str:
    """One inline comment."""
    parts = [
        f"**{SEVERITY_LABEL[finding.severity]}** · {finding.category} · **{_safe(finding.title)}**",
        _safe(finding.explanation),
    ]
    if finding.fix:
        parts.append(f"**Fix:** {_safe(finding.fix)}")
    notes = []
    if finding.doc_section:
        notes.append(f"📖 {_code(finding.doc_section)}")
    if finding.verified_by_check:
        notes.append("✅ confirmed by a failing test in the sandbox")
    if notes:
        parts.append(" · ".join(notes))
    return "\n\n".join(parts)


def summary_body(
    *,
    head_sha: str,
    files: list[FileDiff],
    inline: list[Finding],
    outside_diff: list[Finding],
    over_cap: int,
    fixed: list[OpenFinding],
    still_open: list[OpenFinding],
    checks: list[CheckRecord],
    skipped: list[SkippedFile],
    since_sha: str | None = None,
    note: str | None = None,
) -> str:
    """The review's own body: what was reviewed, counts, and everything that isn't an inline comment."""
    lines = [header(head_sha, files, since_sha=since_sha)]
    if note:
        lines.append(note)
    elif inline or outside_diff:
        lines.append(_counts(inline + outside_diff) + (" (inline below)" if inline else ""))
    else:
        lines.append("✅ No new issues found.")
    if outside_diff:
        lines.append("**On lines the diff doesn't show:**\n" + "\n".join(_bullet(f) for f in outside_diff))
    if over_cap:
        lines.append(f"_…and {over_cap} more inline findings not posted (at most 10 per review)._")
    if fixed:
        lines.append("**Fixed since the last review:**\n" + "\n".join(_open_bullet(f) for f in fixed))
    if still_open:
        lines.append("**Still open from earlier reviews:**\n" + "\n".join(_open_bullet(f) for f in still_open))
    return "\n\n".join(lines) + checks_section(checks) + skipped_section(skipped)


def header(head_sha: str, files: list[FileDiff], *, since_sha: str | None = None) -> str:
    """The reviewed commit and the size of the change."""
    additions = sum(file.additions for file in files)
    deletions = sum(file.deletions for file in files)
    noun = "file" if len(files) == 1 else "files"
    scope = f" · commits since {since_sha[:7]}" if since_sha else ""
    return f"### 🤖 Review of {head_sha[:7]}\n_{len(files)} {noun} changed, +{additions} / −{deletions}{scope}_"


def skipped_section(skipped: list[SkippedFile]) -> str:
    """Footer listing every file left out of the review, so nothing is skipped silently."""
    if not skipped:
        return ""
    items = "\n".join(f"- {_code(file.path)} ({file.reason})" for file in skipped)
    noun = "file" if len(skipped) == 1 else "files"
    return f"\n\n**Not reviewed ({len(skipped)} {noun}):**\n{items}"


def fixed_reply(head_sha: str) -> str:
    return f"✅ Fixed in {head_sha[:7]}."


def _counts(findings: list[Finding]) -> str:
    by = Counter(f.severity for f in findings)
    noun = "finding" if len(findings) == 1 else "findings"
    parts = [f"{SEVERITY_LABEL[s].split()[0]} {by[s]}" for s in ("critical", "warning", "suggestion") if by[s]]
    return f"**{len(findings)} {noun}**: " + " · ".join(parts)


def _bullet(finding: Finding) -> str:
    label = SEVERITY_LABEL[finding.severity]
    return f"- {label} {_code(f'{finding.path}:{finding.line}')} **{_safe(finding.title)}**: {_safe(finding.explanation)}"


def _open_bullet(finding: OpenFinding) -> str:
    return f"- #{finding.id} {_code(f'{finding.path}:{finding.line}')} {_safe(finding.title)}"


def _safe(text: str) -> str:
    """Model-written text: an @mention gets a zero-width space, so it doesn't notify anyone."""
    return _MENTION.sub("@\u200b", text.strip())


def _code(text: str) -> str:
    """A code span; a backtick inside can't end it early."""
    return "`" + text.replace("`", "'") + "`"
