"""The host's checks on the model's findings, before anything is posted."""

import pytest

from reviewer.agent.schemas import Category, Finding, OpenFinding, ReviewResult, Severity
from reviewer.agent.validator import MAX_INLINE, validate
from reviewer.diff.parser import parse_diff

# stats.py: lines 1-3 of the new file are in the diff (1 context, 2-3 added); line 10 isn't.
DIFF = """diff --git a/stats.py b/stats.py
--- a/stats.py
+++ b/stats.py
@@ -1,2 +1,3 @@
 import math
+def mean(xs):
+    return sum(xs) / len(xs)
-old = 1
"""
FILES = parse_diff(DIFF)


def finding(
    line: int = 2,
    *,
    path: str = "stats.py",
    severity: Severity = "warning",
    category: Category = "bug",
    title: str = "t",
    **kw,
) -> Finding:
    return Finding(
        path=path, line=line, severity=severity, category=category, title=title, explanation="e", **kw
    )


def earlier(id: int = 4, *, line: int = 3, category: Category = "bug") -> OpenFinding:
    return OpenFinding(
        id=id, path="stats.py", line=line, severity="warning", category=category, title="old", first_seen_sha="a" * 40
    )


def run(*findings: Finding, fixed: list[int] | None = None, previous=(), confirmed=()):
    result = ReviewResult(findings=list(findings), fixed_previous=fixed or [])
    return validate(result, FILES, previous=previous, confirmed=confirmed)


class TestPlacement:
    @pytest.mark.parametrize("line", [1, 2, 3])  # context and added lines
    def test_a_line_in_the_diff_is_posted_inline(self, line):
        out = run(finding(line))
        assert [f.line for f in out.inline] == [line] and out.summary == [] and out.problems == []

    def test_a_line_outside_the_diff_goes_to_the_summary_without_a_retry(self):
        out = run(finding(10))
        assert out.inline == [] and [f.line for f in out.summary] == [10]
        assert out.problems == []

    def test_a_file_not_in_the_diff_is_a_problem_and_is_dropped(self):
        out = run(finding(path="other.py"))
        assert out.inline == [] and out.summary == []
        assert out.problems == ["finding 1 ('t'): 'other.py' is not a file in this diff"]


class TestDuplicates:
    def test_the_same_problem_twice_is_a_problem_and_the_repeat_is_dropped(self):
        out = run(finding(2, title="a"), finding(2, title="b"))
        assert [f.title for f in out.inline] == ["a"]
        assert out.problems == ["finding 2 ('b') repeats finding 1: report each problem once"]

    def test_another_category_on_the_same_line_is_not_a_duplicate(self):
        out = run(finding(2), finding(2, category="performance"))
        assert len(out.inline) == 2 and out.problems == []

    def test_repeating_an_earlier_open_finding_is_a_problem(self):
        out = run(finding(3), previous=[earlier(4, line=3)])
        assert out.inline == []
        assert out.problems == ["finding 1 ('t') repeats earlier finding id 4: don't report it again"]


class TestCap:
    def test_the_most_severe_are_kept_in_the_models_order_and_the_rest_counted(self):
        # Distinct (line, category) keys so nothing counts as a duplicate.
        categories: list[Category] = ["bug", "security", "error-handling", "performance", "docs-rule", "prompt-injection", "other"]
        warnings = [finding(line, category=c, title=f"w{line}{c}") for line in (2, 3) for c in categories[:5]]
        critical = finding(3, severity="critical", category="prompt-injection", title="c")
        suggestions = [finding(1, severity="suggestion", category=c, title=f"s{c}") for c in categories[:3]]

        out = run(*suggestions, *warnings, critical)

        assert len(out.inline) == MAX_INLINE
        assert out.inline[0].title == "c"
        assert [f.title for f in out.inline[1:]] == [f.title for f in warnings[: MAX_INLINE - 1]]
        assert out.over_cap == len(suggestions) + len(warnings) + 1 - MAX_INLINE
        assert out.problems == []


class TestHostCorrections:
    def test_verified_is_cleared_when_no_check_failed(self):
        out = run(finding(verified_by_check=True))
        assert out.inline[0].verified_by_check is False

    def test_a_failed_check_marks_its_finding_even_if_the_model_did_not(self):
        out = run(finding(title="Mean of [] divides by zero"), confirmed=["mean of []  divides by ZERO"])
        assert out.inline[0].verified_by_check is True
        assert out.problems == []

    def test_a_failed_check_for_another_finding_marks_only_that_one(self):
        out = run(
            finding(2, title="Empty list crashes", verified_by_check=True),
            finding(3, title="Wrong rounding"),
            confirmed=["Wrong rounding"],
        )
        assert [(f.title, f.verified_by_check) for f in out.inline] == [("Empty list crashes", False), ("Wrong rounding", True)]

    def test_a_failed_check_whose_finding_is_missing_is_a_problem(self):
        out = run(finding(title="Something else"), confirmed=["Empty list crashes"])
        assert out.inline[0].verified_by_check is False
        (problem,) = out.problems
        assert "'Empty list crashes'" in problem and "no finding has this title" in problem

    def test_a_check_named_after_no_finding_is_ignored(self):
        out = run(finding(), confirmed=["", "   "])
        assert out.problems == []

    def test_only_known_fixed_ids_are_kept_once(self):
        out = run(fixed=[4, 99, 4, 5], previous=[earlier(4), earlier(5, line=10)])
        assert out.fixed_previous == [4, 5]
