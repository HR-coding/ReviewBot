"""Tests for the retrieval eval metrics and case loading."""

from collections.abc import Sequence
from pathlib import Path

import pytest
from qdrant_client import AsyncQdrantClient

from reviewer.rag.chunker import chunk_markdown
from reviewer.rag.embedder import BGE_QUERY_INSTRUCTION
from reviewer.rag.evaluation import (
    CUTOFFS,
    VARIANTS,
    CaseResult,
    EvalCase,
    cut_at,
    format_report,
    load_cases,
    paced,
    production_cutoff,
    report_variants,
    run_cases,
    run_variants,
    summarize,
    to_json,
    variant_settings,
)
from reviewer.rag.retrieve import DEFAULT_RETRIEVAL_SETTINGS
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


class TestVariants:
    def test_each_variant_runs_without_a_cut(self) -> None:
        for name in VARIANTS:
            settings, _ = variant_settings(name)
            assert (settings.threshold, settings.fused_threshold, settings.rerank_threshold) == (-1.0, 0.0, 0.0)

    @pytest.mark.parametrize(
        ("name", "prefix", "hybrid", "rerank"),
        [
            ("baseline", "", False, False),
            ("prefix", BGE_QUERY_INSTRUCTION, False, False),
            ("hybrid", "", True, False),
            ("prefix+rerank", BGE_QUERY_INSTRUCTION, False, True),
        ],
    )
    def test_settings_per_variant(self, name: str, prefix: str, hybrid: bool, rerank: bool) -> None:
        settings, use_reranker = variant_settings(name)
        assert (settings.query_prefix, settings.hybrid, use_reranker) == (prefix, hybrid, rerank)

    def test_production_cutoff_matches_each_scoring(self) -> None:
        assert production_cutoff("baseline") == DEFAULT_RETRIEVAL_SETTINGS.threshold
        assert production_cutoff("hybrid") == DEFAULT_RETRIEVAL_SETTINGS.fused_threshold
        assert production_cutoff("rerank") == DEFAULT_RETRIEVAL_SETTINGS.rerank_threshold

    def test_cut_at_drops_lower_scores_and_keeps_order(self) -> None:
        (r,) = cut_at([result((SQL,), (SQL, TESTS, OTHER))], 0.75)  # scores .9, .8, .7
        assert (r.retrieved, r.scores) == ((SQL, TESTS), (0.9, 0.8))

    def test_report_has_a_row_per_variant_and_cutoff(self) -> None:
        raw = {"baseline": [result((SQL,), (SQL,))], "hybrid": [result((SQL,), (OTHER, SQL))]}
        text, data = report_variants(raw)
        assert "baseline (cut 0.6)" in text and "hybrid (cut 0)" in text
        assert sum(line.startswith("  hybrid cut ") for line in text.splitlines()) == len(CUTOFFS["hybrid"])
        assert set(data["variants"]) == {"baseline", "hybrid"}
        assert "legend" not in text  # per-case detail only for a single variant

    def test_a_single_variant_report_includes_the_cases(self) -> None:
        text, _ = report_variants({"baseline": [result((SQL,), (SQL,))]})
        assert "legend" in text


@pytest.mark.anyio
@pytest.mark.filterwarnings("ignore:Payload indexes have no effect")
async def test_run_variants_makes_the_reranker_once_and_only_when_needed() -> None:
    client = AsyncQdrantClient(":memory:")
    index = DocIndex(client, KeywordEmbedder())
    await index.ensure_collection()
    await index.index_repo("o/r", "0" * 40, chunk_markdown("docs/security.md", "# Security\n\n## SQL\n\nUse SQL params.\n"))
    made: list[object] = []

    class Reranker:
        def score(self, query: str, passages: Sequence[str]) -> list[float]:
            return [0.5 for _ in passages]

    def make() -> Reranker:
        made.append(1)
        return Reranker()

    async def get_diff(case: EvalCase) -> str:
        return "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,1 +1,2 @@\n x = 1\n+cur.execute(sql)\n"

    cases = [EvalCase("sql", (SQL,))]
    await run_variants(index, "o/r", cases, get_diff, ["baseline", "hybrid"], make)
    assert made == []
    raw = await run_variants(index, "o/r", cases, get_diff, ["rerank", "prefix+rerank"], make)
    await client.close()
    assert made == [1]
    assert raw["rerank"][0].scores == (0.5,)


@pytest.mark.anyio
@pytest.mark.filterwarnings("ignore:Payload indexes have no effect")
async def test_llm_pick_variants_choose_from_twenty_candidates() -> None:
    client = AsyncQdrantClient(":memory:")
    index = DocIndex(client, KeywordEmbedder())
    await index.ensure_collection()
    text = "# Security\n\n## SQL\n\nUse SQL params.\n\n## Logs\n\nLog once.\n"
    await index.index_repo("o/r", "0" * 40, chunk_markdown("docs/security.md", text))
    offered: list[tuple[str, list[str]]] = []

    async def pick(diff: str, candidates: list) -> list:
        offered.append((diff, [c.heading_path for c in candidates]))
        return candidates[-1:]

    async def get_diff(case: EvalCase) -> str:
        return "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,1 +1,2 @@\n x = 1\n+cur.execute(sql)\n"

    cases = [EvalCase("sql", (SQL,))]
    with pytest.raises(ValueError, match="needs a pick function"):
        await run_variants(index, "o/r", cases, get_diff, ["hybrid + llm pick"], lambda: None)  # type: ignore[arg-type,return-value]
    raw = await run_variants(index, "o/r", cases, get_diff, ["hybrid", "hybrid + llm pick"], lambda: None, pick)  # type: ignore[arg-type,return-value]
    await client.close()
    ((diff, headings),) = offered  # only the llm variant asked
    assert diff.startswith("diff --git a/a.py") and len(headings) == 2
    assert raw["hybrid + llm pick"][0].retrieved == (headings[-1],)


@pytest.mark.anyio
async def test_paced_spaces_the_calls(monkeypatch) -> None:
    import asyncio

    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    async def pick(diff: str, candidates: list) -> list:
        return candidates

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    paced_pick = paced(pick, 5.0)
    assert await paced_pick("d", []) == []
    await paced_pick("d", [])
    (wait,) = slept  # the second call waited for the rest of the interval
    assert 4.0 < wait <= 5.0
