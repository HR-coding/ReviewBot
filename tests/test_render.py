"""The Markdown the bot posts: inline comments and the review's summary."""

from reviewer.agent.render import comment_body, fixed_reply, summary_body
from reviewer.agent.schemas import Finding, OpenFinding, Severity
from reviewer.diff.filters import SkippedFile
from reviewer.diff.parser import parse_diff

SHA = "1f0e9d8c7b6a5f4e3d2c1b0a9f8e7d6c5b4a3f2e"
FILES = parse_diff(
    "diff --git a/stats.py b/stats.py\n--- a/stats.py\n+++ b/stats.py\n@@ -1 +1,2 @@\n-x = 1\n+x = 2\n+y = 3\n"
)


def finding(severity: Severity = "warning", **kw) -> Finding:
    fields = dict(path="stats.py", line=2, category="bug", title="Off by one", explanation="Counts one too many.")
    return Finding(severity=severity, **{**fields, **kw})


def open_finding(id: int, title: str = "Old problem") -> OpenFinding:
    return OpenFinding(
        id=id, path="stats.py", line=1, severity="warning", category="bug", title=title, first_seen_sha=SHA
    )


def summary(**kw) -> str:
    args = dict(
        head_sha=SHA, files=FILES, inline=[], outside_diff=[], over_cap=0, fixed=[], still_open=[], checks=[], skipped=[]
    )
    return summary_body(**{**args, **kw})


class TestCommentBody:
    def test_shows_severity_category_title_and_explanation(self):
        body = comment_body(finding())
        assert body == "**🟠 Warning** · bug · **Off by one**\n\nCounts one too many."

    def test_fix_doc_and_verified_are_added_when_present(self):
        body = comment_body(finding(fix="Use < not <=.", doc_section="docs/style.md > Loops", verified_by_check=True))
        assert "**Fix:** Use < not <=." in body
        assert body.endswith("📖 `docs/style.md > Loops` · ✅ confirmed by a failing test in the sandbox")

    def test_model_text_cannot_mention_anyone_or_break_a_code_span(self):
        body = comment_body(finding(title="ping @admin", explanation="cc @org/team", doc_section="a`b"))
        assert "@admin" not in body and "@\u200badmin" in body
        assert "@\u200borg/team" in body
        assert "`a'b`" in body


class TestSummaryBody:
    def test_header_shows_the_commit_and_the_size(self):
        assert summary().startswith(f"### 🤖 Review of {SHA[:7]}\n_1 file changed, +2 / −1_")

    def test_an_incremental_review_names_the_commit_it_starts_after(self):
        assert "+2 / −1 · commits since abcdef1_" in summary(since_sha="abcdef1234")

    def test_no_findings(self):
        assert "✅ No new issues found." in summary()

    def test_counts_by_severity(self):
        text = summary(inline=[finding("critical"), finding()], outside_diff=[finding()])
        assert "**3 findings**: 🔴 1 · 🟠 2 (inline below)" in text

    def test_findings_outside_the_diff_are_listed_in_full(self):
        text = summary(outside_diff=[finding(line=40)])
        assert "**On lines the diff doesn't show:**\n- 🟠 Warning `stats.py:40` **Off by one**: Counts one too many." in text

    def test_findings_over_the_cap_are_counted(self):
        assert "…and 4 more inline findings not posted" in summary(over_cap=4)

    def test_fixed_and_still_open_earlier_findings(self):
        text = summary(fixed=[open_finding(1)], still_open=[open_finding(2, "Still bad")])
        assert "**Fixed since the last review:**\n- #1 `stats.py:1` Old problem" in text
        assert "**Still open from earlier reviews:**\n- #2 `stats.py:1` Still bad" in text

    def test_a_note_replaces_the_findings_line(self):
        text = summary(note="Nothing to review: no text changes.")
        assert "Nothing to review" in text and "No new issues" not in text

    def test_skipped_files_are_listed_last(self):
        text = summary(skipped=[SkippedFile(path="uv.lock", reason="lockfile")])
        assert text.endswith("**Not reviewed (1 file):**\n- `uv.lock` (lockfile)")


def test_fixed_reply_names_the_short_sha():
    assert fixed_reply(SHA) == "✅ Fixed in 1f0e9d8."
