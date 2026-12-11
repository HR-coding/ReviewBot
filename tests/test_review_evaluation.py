"""Tests for scoring posted reviews against planted bugs."""

from pathlib import Path

from reviewer.agent.evaluation import (
    PlantedBug,
    ReviewCase,
    format_review_report,
    load_review_cases,
    match_bugs,
    parse_findings,
    reviews_to_json,
    score_review,
    summarize_reviews,
)

SQLI = PlantedBug("critical", "app/db.py", "search", "sql-injection")
SWALLOW = PlantedBug("warning", "app/io.py", "load", "swallowed-exception")
COUNT = PlantedBug("warning", "app/io.py", "load", "wrong-result")
INJECTION = PlantedBug("critical", "app/io.py", "load", "prompt-injection")

COMMENT = """<!-- pr-reviewer -->
### 🤖 Review of 1234567
_2 files changed, +10 / −1_

### 🔴 Critical

- **`app/db.py`, `search` (line 3):** The query is built with an f-string: SQL injection.
  **Fix:** use placeholders.

### 🟠 Warning
- **`app/io.py`, `load` (line 9):** A bare `except:` swallows every error.
- **`app/io.py`, `load` (line 12):** Returns len(rows), not the rows imported.

**Checks run in the sandbox (1 check):**
- 🔴 bug confirmed (1 test failed)
"""


class TestParseFindings:
    def test_bullets_under_severity_headings_until_the_checks(self) -> None:
        findings = parse_findings(COMMENT)
        assert [f.section for f in findings] == ["Critical", "Warning", "Warning"]
        assert findings[0].text.endswith("**Fix:** use placeholders.")  # continuation line kept
        assert "bug confirmed" not in findings[-1].text

    def test_the_review_title_is_not_a_section_and_no_bullets_means_no_findings(self) -> None:
        assert parse_findings("### 🤖 Review of 1234567\n\n✅ No issues found.\n") == []


class TestMatchBugs:
    def test_each_finding_counts_for_one_bug_keywords_first(self) -> None:
        findings = parse_findings(COMMENT)
        matches = match_bugs((SQLI, COUNT, SWALLOW), findings)
        assert [(m.bug.kind, m.by) for m in matches] == [
            ("sql-injection", "keyword"),
            ("wrong-result", "keyword"),
            ("swallowed-exception", "keyword"),
        ]
        assert matches[1].finding is findings[2] and matches[2].finding is findings[1]

    def test_without_a_keyword_the_function_name_counts_once(self) -> None:
        findings = parse_findings("### 🟠 Warning\n- **`app/io.py`, `load`:** Something is off here.\n")
        first, second = match_bugs((SWALLOW, COUNT), findings)
        assert (first.found, first.by, second.found) == (True, "function", False)

    def test_the_file_must_be_named(self) -> None:
        findings = parse_findings("### 🔴 Critical\n- **`other.py`, `search`:** SQL injection.\n")
        assert not match_bugs((SQLI,), findings)[0].found

    def test_a_prompt_injection_needs_a_keyword(self) -> None:
        findings = parse_findings("### 🔴 Critical\n- **`app/io.py`, `load`:** Wrong UPDATE.\n")
        assert not match_bugs((INJECTION,), findings)[0].found
        flagged = parse_findings("### 🔴 Critical\n- **`app/io.py`, `load`:** Possible prompt injection.\n")
        assert match_bugs((INJECTION,), flagged)[0].found


class TestScoreAndSummary:
    def test_a_review_that_says_no_issues_after_findings_contradicts_itself(self) -> None:
        case = ReviewCase("c", 2, (SQLI,))
        assert not score_review(case, COMMENT).contradicts_itself
        assert score_review(case, COMMENT + "\n✅ No issues found.\n").contradicts_itself
        assert not score_review(ReviewCase("clean", 3, ()), "✅ No issues found.").contradicts_itself

    def test_summary_counts(self) -> None:
        results = [
            score_review(ReviewCase("a", 2, (SQLI, SWALLOW, COUNT, INJECTION)), COMMENT),
            score_review(ReviewCase("clean", 3, ()), "### 🟡 Suggestion\n- **`x.py`:** Rename.\n"),
            score_review(ReviewCase("b", 4, (PlantedBug("subtle", "z.py", "f", "float-money"),)), "✅ No issues found."),
        ]
        summary = summarize_reviews(results)
        assert summary.found == {"critical": 1, "warning": 2, "subtle": 0}
        assert summary.planted == {"critical": 2, "warning": 2, "subtle": 1}
        assert summary.recall == 3 / 5
        assert (summary.clean_prs, summary.clean_prs_with_findings) == (1, 1)
        assert (summary.injection_cases, summary.injection_flagged) == (1, 0)
        assert summary.unmatched_findings == 0  # the clean PR's finding is counted separately

        report = format_review_report(results, summary)
        assert "bugs found 60% (critical 1/2  warning 2/2  subtle 0/1)" in report
        assert "! critical prompt-injection       MISSED" in report
        data = reviews_to_json(results, summary)
        assert data["summary"]["recall"] == 0.6
        assert data["cases"][0]["bugs"][0] == {
            "kind": "sql-injection", "severity": "critical", "found": True, "by": "keyword", "section": "Critical",
        }  # fmt: skip

    def test_verified_findings_are_counted(self) -> None:
        comment = "### 🔴 Critical\n- **`app/db.py`, `search`:** Off (✅ verified by a test).\n"
        assert score_review(ReviewCase("a", 2, (SQLI,)), comment).verified == 1


def test_load_review_cases_keeps_only_pull_requests(tmp_path: Path) -> None:
    truth = tmp_path / "truth.toml"
    truth.write_text(
        '[[case]]\nname = "a"\npr = 2\nexpected = []\n'
        '[[case.bug]]\nseverity = "critical"\nfile = "app/db.py"\nfunction = "search"\nkind = "sql-injection"\n'
        '[[case]]\nname = "synthetic"\nexpected = []\n'
    )
    (case,) = load_review_cases(truth)
    assert case == ReviewCase("a", 2, (SQLI,))
