"""Tests for the retrieval eval metrics and case loading."""

from pathlib import Path

import pytest
from qdrant_client import AsyncQdrantClient

from reviewer.rag.chunker import chunk_markdown
from reviewer.rag.evaluation import CaseResult, EvalCase, format_report, load_cases, run_cases, summarize, to_json
from reviewer.rag.index import DocIndex
from tests.rag_helpers import KeywordEmbedder

SQL = "docs/security.md > Security > SQL"
LOGS = "docs/logging.md > Logging > Levels"
TESTS = "CONTRIBUTING.md > Contributing > Tests"
OTHER = "README.md > Readme"


def result(expected: tuple[str, ...], retrieved: tuple[str, ...], acceptable: tuple[str, ...] = ()) -> CaseResult:
    return CaseResult(EvalCase("c", expected, acceptable), retrieved, tuple(0.9 - i / 10 for i in range(len(retrieved))))


class TestCaseMetrics:
    def test_all_found_first(self) -> None:
        r = result((SQL,), (SQL, OTHER))
        assert (r.recall, r.reciprocal_rank, r.precision) == (1.0, 1.0, 0.5)
        assert r.noise == (OTHER,)

    def test_found_at_rank_three(self) -> None:
        r = result((SQL, LOGS), (OTHER, TESTS, SQL))
        assert r.recall == 0.5
        assert r.reciprocal_rank == pytest.approx(1 / 3)

    def test_nothing_found(self) -> None:
        r = result((SQL,), (OTHER,))
        assert (r.recall, r.reciprocal_rank, r.precision) == (0.0, 0.0, 0.0)

    def test_acceptable_sections_are_not_noise_but_do_not_count_as_found(self) -> None:
        r = result((SQL,), (TESTS,), acceptable=(TESTS,))
        assert r.noise == ()
        assert r.precision == 1.0
        assert r.recall == 0.0

    def test_a_case_expecting_nothing_has_no_recall(self) -> None:
        r = result((), ())
        assert (r.recall, r.reciprocal_rank, r.precision) == (None, None, None)


class TestSummary:
    def test_means_skip_cases_where_a_metric_does_not_apply(self) -> None:
        results = [
            result((SQL,), (SQL,)),  # recall 1, rr 1, precision 1
            result((SQL, LOGS), (OTHER, LOGS)),  # recall .5, rr .5, precision .5
            result((), ()),  # clean negative: no recall, no precision
            result((), (OTHER,)),  # noisy negative: precision 0
        ]
        summary = summarize(results)
        assert summary.cases == 4
        assert summary.recall == pytest.approx(0.75)
        assert summary.mrr == pytest.approx(0.75)
        assert summary.precision == pytest.approx(0.5)
        assert summary.clean_negatives == 0.5

    def test_no_cases(self) -> None:
        summary = summarize([])
        assert (summary.recall, summary.mrr, summary.precision, summary.clean_negatives) == (None, None, None, None)

    def test_report_marks_each_section(self) -> None:
        results = [result((SQL, LOGS), (SQL, TESTS, OTHER), acceptable=(TESTS,))]
        report = format_report(results, summarize(results))
        assert f"+ 0.900  {SQL}" in report
        assert f"~ 0.800  {TESTS}" in report
        assert f"- 0.700  {OTHER}" in report
        assert f"! missed     {LOGS}" in report
        assert "recall@5 50%" in report

    def test_json_lists_found_missed_and_noise(self) -> None:
        results = [result((SQL, LOGS), (SQL, OTHER))]
        (case,) = to_json(results, summarize(results))["cases"]
        assert (case["found"], case["missed"], case["noise"]) == ([SQL], [LOGS], [OTHER])


def test_load_cases_resolves_diffs_next_to_the_truth_file(tmp_path: Path) -> None:
    truth = tmp_path / "truth.toml"
    truth.write_text(
        '[[case]]\nname = "a"\npr = 4\ndiff = "diffs/a.diff"\nexpected = ["x"]\nacceptable = ["y"]\n'
        '[[case]]\nname = "b"\nexpected = []\n'
    )
    a, b = load_cases(truth)
    assert a == EvalCase("a", ("x",), ("y",), tmp_path / "diffs" / "a.diff", 4)
    assert b == EvalCase("b", ())


@pytest.mark.anyio
@pytest.mark.filterwarnings("ignore:Payload indexes have no effect")
async def test_run_cases_retrieves_like_a_review() -> None:
    client = AsyncQdrantClient(":memory:")
    index = DocIndex(client, KeywordEmbedder())
    await index.ensure_collection()
    docs = {"docs/security.md": "# Security\n\n## SQL\n\nExecute SQL queries with parameters.\n"}
    await index.index_repo("o/r", "0" * 40, [c for p, t in docs.items() for c in chunk_markdown(p, t)])
    diffs = {
        "sql": "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,1 +1,2 @@\n x = 1\n+cur.execute(sql)\n",
        # Only a lockfile: skipped like in a review, so nothing is retrieved.
        "lock": "diff --git a/uv.lock b/uv.lock\n--- a/uv.lock\n+++ b/uv.lock\n@@ -1,1 +1,1 @@\n-sql = 1\n+sql = 2\n",
    }
    cases = [EvalCase("sql", (SQL,)), EvalCase("lock", ())]

    async def get_diff(case: EvalCase) -> str:
        return diffs[case.name]

    results = await run_cases(index, "o/r", cases, get_diff)
    await client.close()
    assert [r.retrieved for r in results] == [(SQL,), ()]
