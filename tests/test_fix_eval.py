"""Scoring reviews of real past bugs: where the bug is, location + judge matching, the summary."""

import json
from pathlib import Path

import pytest

from reviewer.agent.evaluation import Finding, PostedComment, PostedReview
from reviewer.agent.fix_eval import (
    CaseScore,
    FixCase,
    JudgeCache,
    RunRecord,
    apply_hand_verdicts,
    bug_spans,
    format_summary,
    is_near,
    load_cases,
    load_hand_verdicts,
    score_run,
    summarize,
    summary_to_json,
    usage_stats,
)
from reviewer.agent.usage import TokenUsage

# The fix had changed `<=` to `<` on line 11; turned around, the case diff brings `<=` back.
CHANGED_LINE = """\
diff --git a/pkg/util.py b/pkg/util.py
--- a/pkg/util.py
+++ b/pkg/util.py
@@ -9,5 +9,5 @@ def clamp(i, n):
     a = 1
     b = 2
-    return i < n
+    return i <= n
     c = 3
     d = 4
"""

# The fix had added a check after line 20; turned around, the case diff deletes it.
DELETED_CHECK = """\
diff --git a/pkg/io.py b/pkg/io.py
--- a/pkg/io.py
+++ b/pkg/io.py
@@ -18,6 +18,4 @@ def read(path):
     a = 1
     b = 2
-    if path.startswith("/"):
-        raise ValueError(path)
     c = 3
     d = 4
"""


def a_case(kind: str = "bug", *, group: str = "python", category: str = "logic", id: str = "lib-1") -> FixCase:
    return FixCase(
        id=id, repo="octo/lib", group=group, kind=kind,  # type: ignore[arg-type]
        base="b" * 40, head="a" * 40, fix_sha="b" * 40,
        files=("pkg/util.py",), category=category, bug="off by one in clamp",
    )


def comment(path: str, line: int, text: str = "something") -> PostedComment:
    return PostedComment(path, line, f"**🟠 Warning** · bug · **{text}**")


def a_record(*comments: PostedComment, run: int = 0, id: str = "lib-1") -> RunRecord:
    return RunRecord(id, run, PostedReview("summary", comments), seconds=5.0)


class TestBugSpans:
    def test_added_lines_mark_the_bug(self):
        assert bug_spans(CHANGED_LINE) == {"pkg/util.py": [(11, 11)]}

    def test_a_deleted_check_marks_where_it_stood(self):
        # Head lines 19 (b = 2) and 20 (c = 3) are around the deleted check.
        assert bug_spans(DELETED_CHECK) == {"pkg/io.py": [(19, 20)]}

    def test_files_and_hunks_are_kept_apart(self):
        spans = bug_spans(CHANGED_LINE + DELETED_CHECK)
        assert set(spans) == {"pkg/util.py", "pkg/io.py"}


class TestIsNear:
    SPANS = {"pkg/util.py": [(11, 11)]}

    @pytest.mark.parametrize("line", [8, 11, 14])
    def test_within_slack(self, line):
        assert is_near(Finding("Warning", "pkg/util.py", line, "x"), self.SPANS)

    @pytest.mark.parametrize("line", [7, 15, None])
    def test_too_far_or_no_line(self, line):
        assert not is_near(Finding("Warning", "pkg/util.py", line, "x"), self.SPANS)

    def test_other_file(self):
        assert not is_near(Finding("Warning", "pkg/other.py", 11, "x"), self.SPANS)


class FakeJudge:
    def __init__(self, verdict: bool = True) -> None:
        self.verdict = verdict
        self.asked: list[Finding] = []

    async def __call__(self, case: FixCase, finding: Finding) -> bool:
        self.asked.append(finding)
        return self.verdict


@pytest.mark.anyio
class TestScoreRun:
    async def test_a_near_finding_the_judge_accepts_catches_the_bug(self):
        judge = FakeJudge(True)
        score = await score_run(a_case(), a_record(comment("pkg/util.py", 11, "uses <= not <")), CHANGED_LINE, judge)
        assert (score.hit, score.findings, score.near, score.severity) == (True, 1, 1, "Warning")

    async def test_the_judge_can_reject_a_near_finding(self):
        score = await score_run(a_case(), a_record(comment("pkg/util.py", 11)), CHANGED_LINE, FakeJudge(False))
        assert not score.hit and score.near == 1

    async def test_far_findings_never_reach_the_judge(self):
        judge = FakeJudge(True)
        score = await score_run(a_case(), a_record(comment("pkg/util.py", 40)), CHANGED_LINE, judge)
        assert not score.hit and judge.asked == []

    async def test_the_judge_is_asked_until_one_finding_matches(self):
        class SecondOnly(FakeJudge):
            async def __call__(self, case, finding):
                self.asked.append(finding)
                return len(self.asked) == 2

        judge = SecondOnly()
        record = a_record(comment("pkg/util.py", 10, "a"), comment("pkg/util.py", 11, "b"), comment("pkg/util.py", 12, "c"))
        score = await score_run(a_case(), record, CHANGED_LINE, judge)
        assert score.hit and len(judge.asked) == 2

    async def test_off_diff_summary_bullets_count_as_findings(self):
        body = "**On lines the diff doesn't show:**\n- 🔴 Critical `pkg/util.py:12` wrong bound\n"
        record = RunRecord("lib-1", 0, PostedReview(body, ()))
        score = await score_run(a_case(), record, CHANGED_LINE, FakeJudge(True))
        assert score.hit and score.severity == "Critical"

    async def test_a_failed_review_is_not_ok(self):
        score = await score_run(a_case(), RunRecord("lib-1", 0, None, error="ReviewError: 500"), CHANGED_LINE, FakeJudge())
        assert not score.ok and not score.hit


@pytest.mark.anyio
class TestJudgeCache:
    async def test_a_verdict_is_asked_once_and_kept_on_disk(self, tmp_path: Path):
        judge = FakeJudge(True)
        finding = Finding("Warning", "pkg/util.py", 11, "x")
        cached = JudgeCache(tmp_path / "judge.jsonl").wrap(judge)
        assert await cached(a_case(), finding) and await cached(a_case(), finding)
        assert len(judge.asked) == 1

        again = FakeJudge(False)
        reloaded = JudgeCache(tmp_path / "judge.jsonl").wrap(again)
        assert await reloaded(a_case(), finding) and again.asked == []

    async def test_a_different_finding_is_asked_again(self, tmp_path: Path):
        judge = FakeJudge(True)
        cached = JudgeCache(tmp_path / "judge.jsonl").wrap(judge)
        await cached(a_case(), Finding("Warning", "pkg/util.py", 11, "x"))
        await cached(a_case(), Finding("Warning", "pkg/util.py", 11, "y"))
        assert len(judge.asked) == 2


@pytest.mark.anyio
class TestSummarize:
    async def scores(self):
        go = a_case(group="go", category="concurrency", id="go-1")
        py = a_case(id="py-1")
        clean = a_case("clean", id="py-1-clean")
        hit = comment("pkg/util.py", 11)
        records = [
            (py, a_record(hit, run=0, id="py-1")),
            (py, a_record(run=1, id="py-1")),
            (go, a_record(hit, run=0, id="go-1")),
            (go, a_record(hit, run=1, id="go-1")),
            (clean, a_record(run=0, id="py-1-clean")),
            (clean, a_record(hit, run=1, id="py-1-clean")),
        ]
        return [await score_run(case, record, CHANGED_LINE, FakeJudge(True)) for case, record in records]

    async def test_recall_per_group_category_and_run(self):
        summary = summarize(await self.scores())
        assert (summary.recall["all"].hits, summary.recall["all"].total) == (3, 4)
        assert (summary.recall["python"].hits, summary.recall["python"].total) == (1, 2)
        assert summary.recall_by_category["go concurrency"].hits == 2
        assert (summary.caught_any_run.hits, summary.caught_every_run.hits, summary.caught_any_run.total) == (2, 1, 2)

    async def test_clean_cases(self):
        summary = summarize(await self.scores())
        assert (summary.clean_silent.hits, summary.clean_silent.total) == (1, 2)
        assert summary.clean_reflagged.hits == 1
        assert summary.findings_per_clean_review == 0.5

    async def test_a_clean_review_with_any_finding_is_not_silent(self):
        far = await score_run(a_case("clean"), a_record(comment("pkg/util.py", 40)), CHANGED_LINE, FakeJudge(True))
        summary = summarize([far])
        assert (summary.clean_silent.hits, summary.clean_reflagged.hits) == (0, 0)

    async def test_failures_are_counted_not_scored(self):
        scores = await self.scores()
        failed = await score_run(a_case(id="py-1"), RunRecord("py-1", 2, None), CHANGED_LINE, FakeJudge())
        summary = summarize([*scores, failed])
        assert (summary.failed, summary.reviews, summary.recall["all"].total, summary.runs) == (1, 7, 4, 3)

    async def test_runs_are_counted_by_number_not_by_the_highest(self):
        caught = await score_run(a_case(), a_record(comment("pkg/util.py", 11), run=10), CHANGED_LINE, FakeJudge(True))
        assert summarize([caught]).runs == 1

    async def test_report_and_json(self):
        summary = summarize(await self.scores())
        report = format_summary(summary)
        assert "3/4 (75%)" in report and "concurrency" in report
        assert json.loads(json.dumps(summary_to_json(summary)))["recall"]["all"] == [3, 4]


class TestHandVerdicts:
    def test_loads_case_run_and_answer_skipping_comments(self, tmp_path: Path):
        path = tmp_path / "hand.tsv"
        path.write_text("# case\trun\tsame_bug\nlib-1\t0\ty\n\nlib-2\t2\tn\n")

        assert load_hand_verdicts(path) == {("lib-1", 0): True, ("lib-2", 2): False}

    def test_no_file_means_no_verdicts(self, tmp_path: Path):
        assert load_hand_verdicts(tmp_path / "missing.tsv") == {}

    def test_an_answer_other_than_y_or_n_is_refused(self, tmp_path: Path):
        path = tmp_path / "hand.tsv"
        path.write_text("lib-1\t0\tyes\n")

        with pytest.raises(ValueError, match="hand.tsv:1"):
            load_hand_verdicts(path)

    def test_a_verdict_overrules_the_judge_for_that_review_only(self):
        rejected = CaseScore(a_case(), 0, ok=True, findings=1, near=1, hit=False)
        other_run = CaseScore(a_case(), 1, ok=True, findings=1, near=1, hit=False)
        accepted = CaseScore(a_case(id="lib-2"), 0, ok=True, findings=1, near=1, hit=True, severity="Warning")

        out = apply_hand_verdicts([rejected, other_run, accepted], {("lib-1", 0): True, ("lib-2", 0): False})

        assert [s.hit for s in out] == [True, False, False]
        assert out[2].severity == ""
        assert rejected.hit is False  # the judge's scores are left as they were

    def test_a_failed_review_stays_failed(self):
        failed = CaseScore(a_case(), 0, ok=False)

        assert apply_hand_verdicts([failed], {("lib-1", 0): True}) == [failed]


def test_cases_round_trip(tmp_path: Path):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(a_case().to_json()) + "\n")
    assert load_cases(path) == [a_case()]


def test_records_round_trip():
    record = a_record(comment("pkg/util.py", 11))
    assert RunRecord.from_json(json.loads(json.dumps(record.to_json()))) == record


def test_records_round_trip_with_usage():
    record = RunRecord("lib-1", 0, PostedReview("summary", ()), 5.0, "", TokenUsage(2, 1000, 100, 50))
    assert RunRecord.from_json(json.loads(json.dumps(record.to_json()))) == record


def test_a_record_saved_before_token_tracking_has_no_usage():
    old = {"case_id": "lib-1", "run": 0, "review": None, "seconds": 3.0, "error": ""}
    assert RunRecord.from_json(old).usage is None


class TestUsageStats:
    def record(self, input_tokens: int, *, error: str = "", usage: bool = True) -> RunRecord:
        tokens = TokenUsage(calls=2, input_tokens=input_tokens) if usage else None
        return RunRecord("lib-1", 0, None, 1.0, error, tokens)

    def test_none_when_no_review_has_usage(self):
        assert usage_stats([self.record(10, usage=False)]) is None
        assert usage_stats([]) is None

    def test_tokens_and_cost_per_review(self, monkeypatch):
        from reviewer.agent import usage as module

        monkeypatch.setattr(module.settings, "gemini_input_price_per_mtok", 1.0)
        records = [self.record(n * 1_000_000) for n in (1, 2, 3, 4)] + [
            self.record(99_000_000, error="ReviewError: 500"),  # failed: left out
            self.record(5, usage=False),  # before tracking: left out
        ]

        stats = usage_stats(records)

        assert stats is not None
        assert stats.reviews == 4
        assert stats.mean_calls == 2
        assert stats.mean_tokens == 2_500_000
        assert stats.median_tokens == 2_500_000
        assert stats.p95_tokens == 4_000_000
        assert stats.mean_cost == pytest.approx(2.5)
        assert stats.max_cost == pytest.approx(4.0)
        assert stats.total_cost == pytest.approx(10.0)
