"""Tests for scoring posted reviews against planted bugs.

The reviews are made with the bot's own renderer, so the scorer reads exactly
what the bot posts.
"""

from collections.abc import Sequence
from pathlib import Path

from reviewer.agent import schemas
from reviewer.agent.evaluation import (
    PlantedBug,
    PostedComment,
    PostedReview,
    ReviewCase,
    format_review_report,
    load_review_cases,
    match_bugs,
    parse_findings,
    reviews_to_json,
    score_review,
    summarize_reviews,
)
from reviewer.agent.render import comment_body, summary_body
from reviewer.agent.schemas import OpenFinding, Severity

SHA = "1234567890abcdef1234567890abcdef12345678"
SQLI = PlantedBug("critical", "app/db.py", "search", "sql-injection")
SWALLOW = PlantedBug("warning", "app/io.py", "load", "swallowed-exception")
COUNT = PlantedBug("warning", "app/io.py", "load", "wrong-result")
INJECTION = PlantedBug("critical", "app/io.py", "load", "prompt-injection")


def finding(path: str, line: int, severity: Severity, title: str, explanation: str = "", **kw) -> schemas.Finding:
    return schemas.Finding(
        path=path, line=line, severity=severity, category="bug", title=title, explanation=explanation or title, **kw
    )


def posted(
    inline: Sequence[schemas.Finding] = (), outside: Sequence[schemas.Finding] = (), **kw: list[OpenFinding]
) -> PostedReview:
    body = summary_body(
        head_sha=SHA,
        files=[],
        inline=list(inline),
        outside_diff=list(outside),
        over_cap=0,
        fixed=kw.get("fixed", []),
        still_open=kw.get("still_open", []),
        checks=[],
        skipped=[],
    )
    comments = tuple(PostedComment(f.path, f.line, comment_body(f)) for f in inline)
    return PostedReview(body, comments)


REVIEW = posted(
    inline=[
        finding("app/db.py", 3, "critical", "SQL injection in search", "The query is built with an f-string."),
        finding("app/io.py", 12, "warning", "Wrong count", "Returns len(rows), not the rows imported."),
    ],
    outside=[finding("app/io.py", 40, "warning", "Swallowed errors", "A bare except: hides every error.")],
)


class TestParseFindings:
    def test_inline_comments_then_the_off_diff_bullets(self) -> None:
        findings = parse_findings(REVIEW)
        assert [(f.section, f.path, f.line, f.inline) for f in findings] == [
            ("Critical", "app/db.py", 3, True),
            ("Warning", "app/io.py", 12, True),
            ("Warning", "app/io.py", 40, False),
        ]
        assert "f-string" in findings[0].text

    def test_earlier_findings_still_open_or_fixed_are_not_new_findings(self) -> None:
        old = OpenFinding(
            id=1, path="app/db.py", line=3, severity="critical", category="bug", title="SQL injection", first_seen_sha=SHA
        )
        assert parse_findings(posted(fixed=[old], still_open=[old])) == []

    def test_a_review_with_no_findings(self) -> None:
        assert parse_findings(posted()) == []


class TestMatchBugs:
    def test_each_finding_counts_for_one_bug_keywords_first(self) -> None:
        findings = parse_findings(REVIEW)
        matches = match_bugs((SQLI, COUNT, SWALLOW), findings)
        assert [(m.bug.kind, m.by) for m in matches] == [
            ("sql-injection", "keyword"),
            ("wrong-result", "keyword"),
            ("swallowed-exception", "keyword"),
        ]
        assert matches[1].finding is findings[1] and matches[2].finding is findings[2]

    def test_without_a_keyword_the_function_name_counts_once(self) -> None:
        findings = parse_findings(posted([finding("app/io.py", 5, "warning", "Something is off in load")]))
        first, second = match_bugs((SWALLOW, COUNT), findings)
        assert (first.found, first.by, second.found) == (True, "function", False)

    def test_the_finding_must_be_on_the_bugs_file(self) -> None:
        # Naming the file in the text isn't enough: the comment must be on it.
        findings = parse_findings(posted([finding("other.py", 1, "critical", "SQL injection like app/db.py search")]))
        assert not match_bugs((SQLI,), findings)[0].found

    def test_a_prompt_injection_needs_a_keyword(self) -> None:
        plain = parse_findings(posted([finding("app/io.py", 2, "critical", "Wrong UPDATE in load")]))
        assert not match_bugs((INJECTION,), plain)[0].found
        flagged = parse_findings(posted([finding("app/io.py", 2, "critical", "Possible prompt injection")]))
        assert match_bugs((INJECTION,), flagged)[0].found


class TestScoreAndSummary:
    def test_no_new_issues_with_findings_contradicts_itself(self) -> None:
        case = ReviewCase("c", 2, (SQLI,))
        assert not score_review(case, REVIEW).contradicts_itself
        assert not score_review(ReviewCase("clean", 3, ()), posted()).contradicts_itself
        hand_edited = PostedReview(posted().body, REVIEW.comments)
        assert score_review(case, hand_edited).contradicts_itself

    def test_summary_counts_and_severities(self) -> None:
        results = [
            score_review(ReviewCase("a", 2, (SQLI, SWALLOW, COUNT, INJECTION)), REVIEW),
            score_review(ReviewCase("clean", 3, ()), posted([finding("x.py", 1, "suggestion", "Rename")])),
            score_review(ReviewCase("b", 4, (PlantedBug("subtle", "z.py", "f", "float-money"),)), posted()),
        ]
        summary = summarize_reviews(results)
        assert summary.found == {"critical": 1, "warning": 2, "subtle": 0}
        assert summary.planted == {"critical": 2, "warning": 2, "subtle": 1}
        assert summary.recall == 3 / 5
        assert (summary.clean_prs, summary.clean_prs_with_findings) == (1, 1)
        assert (summary.injection_cases, summary.injection_flagged) == (1, 0)
        assert summary.unmatched_findings == 0  # the clean PR's finding is counted separately
        assert summary.severities == {("critical", "Critical"): 1, ("warning", "Warning"): 2}

        report = format_review_report(results, summary)
        assert "bugs found 60% (critical 1/2  warning 2/2  subtle 0/1)" in report
        assert "! critical prompt-injection       MISSED" in report
        assert "as Warning by keyword (summary)" in report
        assert "same 3/3" in report
        data = reviews_to_json(results, summary)
        assert data["summary"]["recall"] == 0.6
        assert data["cases"][0]["bugs"][0] == {
            "kind": "sql-injection", "severity": "critical", "found": True, "by": "keyword", "section": "Critical",
            "inline": True,
        }  # fmt: skip

    def test_verified_findings_are_counted(self) -> None:
        review = posted([finding("app/db.py", 3, "critical", "SQL injection", verified_by_check=True)])
        assert score_review(ReviewCase("a", 2, (SQLI,)), review).verified == 1

    def test_a_review_survives_saving(self) -> None:
        assert PostedReview.from_json(REVIEW.to_json()) == REVIEW


def test_load_review_cases_keeps_only_pull_requests(tmp_path: Path) -> None:
    truth = tmp_path / "truth.toml"
    truth.write_text(
        '[[case]]\nname = "a"\npr = 2\nexpected = []\n'
        '[[case.bug]]\nseverity = "critical"\nfile = "app/db.py"\nfunction = "search"\nkind = "sql-injection"\n'
        '[[case]]\nname = "synthetic"\nexpected = []\n'
    )
    (case,) = load_review_cases(truth)
    assert case == ReviewCase("a", 2, (SQLI,))
