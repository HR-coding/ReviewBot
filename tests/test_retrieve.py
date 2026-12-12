"""Tests for finding the repo docs relevant to a pull request."""

from collections.abc import AsyncGenerator, Sequence

import pytest
from qdrant_client import AsyncQdrantClient

from reviewer.diff.parser import FileDiff, parse_diff
from reviewer.rag.chunker import chunk_markdown
from reviewer.rag.index import DocHit, DocIndex
from reviewer.rag.retrieve import (
    DEFAULT_RETRIEVAL_SETTINGS,
    RetrievalSettings,
    file_query,
    find_docs,
    is_test_path,
    rerank,
    select,
    symbols,
    with_limit,
)
from tests.rag_helpers import FakeEmbedder, KeywordEmbedder

REPO = "octo-org/sample-repo"
OTHER_REPO = "octo-org/other-repo"
SHA = "1f0e9d8c7b6a5f4e3d2c1b0a9f8e7d6c5b4a3f2e"


def file_diff(path: str, added: list[str], *, removed: tuple[str, ...] = (), context: str = "x = 1", section: str = "") -> FileDiff:
    """One file with one hunk: a context line, then the removed lines, then the added lines."""
    old_count = 1 + len(removed)
    new_count = 1 + len(added)
    header = f"@@ -1,{old_count} +1,{new_count} @@" + (f" {section}" if section else "")
    body = f" {context}\n" + "".join(f"-{line}\n" for line in removed) + "".join(f"+{line}\n" for line in added)
    (file,) = parse_diff(f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n{header}\n{body}")
    return file


class TestSymbols:
    def test_hunk_header_context_is_a_symbol(self) -> None:
        file = file_diff("stats.py", ["    total = 0"], section="def moving_average(values, window):")
        assert symbols(file) == ["moving_average"]

    @pytest.mark.parametrize(
        ("line", "name"),
        [
            ("def mean(xs):", "mean"),
            ("    async def fetch(self):", "fetch"),
            ("class Store:", "Store"),
            ("export default async function handler(req) {", "handler"),
            ("function* walk(tree) {", "walk"),
            ("func (s *Server) Serve(addr string) error {", "Serve"),
            ("func main() {", "main"),
            ("from app.db import connect", "app.db"),
            ("import sqlite3", "sqlite3"),
            ("import java.util.List;", "java.util.List"),
        ],
    )
    def test_names_from_added_definitions_and_imports(self, line: str, name: str) -> None:
        assert symbols(file_diff("f", [line])) == [name]

    def test_removed_and_context_lines_are_ignored(self) -> None:
        file = file_diff("a.py", ["x = 2"], removed=("def old():",), context="def unchanged():")
        assert symbols(file) == []

    def test_first_seen_order_without_repeats(self) -> None:
        file = file_diff("a.py", ["import os", "def b():", "import os", "def a():"], section="def b():")
        assert symbols(file) == ["b", "os", "a"]


class TestFileQuery:
    def test_path_then_symbols_then_added_lines(self) -> None:
        file = file_diff("app/db.py", ["def get(conn):", "", "    return conn.execute(q)"], removed=("old = 1",))
        assert file_query(file) == "app/db.py\nSymbols: get\ndef get(conn):\n    return conn.execute(q)"

    def test_no_symbols_line_when_there_are_none(self) -> None:
        assert file_query(file_diff("a.txt", ["hello"])) == "a.txt\nhello"

    def test_a_file_with_nothing_added_has_no_query(self) -> None:
        assert file_query(file_diff("a.py", [], removed=("x = 1",))) is None
        assert file_query(file_diff("a.py", ["   "])) is None

    def test_long_changes_are_cut_at_a_line_boundary(self) -> None:
        lines = [f"line_{i} = {i}" for i in range(200)]
        query = file_query(file_diff("a.py", lines), max_chars=100)
        assert query is not None
        assert len(query) <= 100
        assert query.split("\n")[-1] in lines  # the last line is whole
        assert query.startswith("a.py\nline_0 = 0\n")

    def test_an_overlong_path_is_cut_too(self) -> None:
        query = file_query(file_diff("d/" * 100 + "a.py", ["x = 1"]), max_chars=50)
        assert query is not None
        assert len(query) == 50


def hit(id: str, score: float, text: str = "t", path: str = "a.md", start_line: int = 1) -> DocHit:
    return DocHit(id=id, score=score, path=path, heading_path=path, text=text, start_line=start_line, end_line=start_line)


class TestSelect:
    def test_each_chunk_once_at_its_best_score_best_first(self) -> None:
        # "b" scores higher in the second query, "a" in the first: order must not matter.
        results = [[hit("a", 0.7), hit("b", 0.65)], [hit("b", 0.9), hit("a", 0.62), hit("c", 0.61)]]
        chosen = select(results, max_results=5, max_chars=1000)
        assert [(h.id, h.score) for h in chosen] == [("b", 0.9), ("a", 0.7), ("c", 0.61)]

    def test_count_limit(self) -> None:
        results = [[hit(str(i), 0.9 - i / 100) for i in range(10)]]
        assert [h.id for h in select(results, max_results=3, max_chars=1000)] == ["0", "1", "2"]

    def test_character_budget_skips_a_chunk_that_does_not_fit_and_keeps_going(self) -> None:
        results = [[hit("big", 0.9, "x" * 80), hit("huge", 0.8, "x" * 50), hit("small", 0.7, "x" * 20)]]
        assert [h.id for h in select(results, max_results=5, max_chars=100)] == ["big", "small"]

    def test_nothing_in_nothing_out(self) -> None:
        assert select([], max_results=5, max_chars=100) == []
        assert select([[], []], max_results=5, max_chars=100) == []


DOCS = {
    "docs/security.md": "# Security\n\n## SQL\n\nNever build an SQL query with f-strings; execute with parameters.\n",
    "docs/logging.md": "# Logging\n\n## Levels\n\nUse logger.error with exc_info; log failures once.\n",
    "CONTRIBUTING.md": "# Contributing\n\n## Tests\n\nEvery change needs a pytest test with an assert.\n",
}


@pytest.fixture
async def index() -> AsyncGenerator[DocIndex, None]:
    client = AsyncQdrantClient(":memory:")
    doc_index = DocIndex(client, KeywordEmbedder())
    await doc_index.ensure_collection()
    chunks = [c for path, text in DOCS.items() for c in chunk_markdown(path, text)]
    await doc_index.index_repo(REPO, SHA, chunks)
    yield doc_index
    await client.close()


SQL = "docs/security.md > Security > SQL"
LOGS = "docs/logging.md > Logging > Levels"
TESTS = "CONTRIBUTING.md > Contributing > Tests"
# Vector search only, cut at a cosine threshold.
DENSE = RetrievalSettings(hybrid=False)


@pytest.mark.anyio
@pytest.mark.filterwarnings("ignore:Payload indexes have no effect")
class TestFindDocsDense:
    async def test_an_sql_change_finds_only_the_sql_section(self, index: DocIndex) -> None:
        files = [file_diff("app/db.py", ['cur.execute(f"SELECT * FROM t WHERE id = {i}")'])]
        found = await find_docs(index, REPO, files, limits=DENSE)
        assert [h.heading_path for h in found] == ["docs/security.md > Security > SQL"]
        assert found[0].text.startswith("## SQL")

    async def test_results_from_several_files_are_merged(self, index: DocIndex) -> None:
        files = [
            file_diff("app/db.py", ["cur.execute(sql_query)"]),
            file_diff("tests/test_db.py", ["def test_db():", "    assert run_pytest()"]),
        ]
        found = await find_docs(index, REPO, files, limits=RetrievalSettings(hybrid=False, skip_test_files=False))
        assert {h.heading_path for h in found} == {
            "docs/security.md > Security > SQL",
            "CONTRIBUTING.md > Contributing > Tests",
        }

    async def test_an_unrelated_change_finds_nothing(self, index: DocIndex) -> None:
        assert await find_docs(index, REPO, [file_diff("calc.py", ["return a + b"])], limits=DENSE) == []

    async def test_another_repos_docs_are_never_returned(self, index: DocIndex) -> None:
        files = [file_diff("app/db.py", ["cur.execute(sql_query)"])]
        assert await find_docs(index, OTHER_REPO, files) == []

    async def test_no_added_lines_means_no_search(self, index: DocIndex) -> None:
        embedder = index._embedder  # pyright: ignore[reportPrivateUsage]
        assert isinstance(embedder, KeywordEmbedder)
        assert await find_docs(index, REPO, [file_diff("a.py", [], removed=("sql = 1",))]) == []
        assert embedder.queries == []

    async def test_limits_are_applied(self, index: DocIndex) -> None:
        files = [file_diff("a.py", ["execute sql; logger.error; assert in pytest"])]
        found = await find_docs(index, REPO, files, limits=RetrievalSettings(hybrid=False, threshold=0.1, max_results=2))
        assert len(found) == 2
        assert found[0].score >= found[1].score

    async def test_the_query_prefix_is_put_before_each_query(self, index: DocIndex) -> None:
        embedder = index._embedder  # pyright: ignore[reportPrivateUsage]
        assert isinstance(embedder, KeywordEmbedder)
        await find_docs(index, REPO, [file_diff("a.py", ["x = 2"])], limits=RetrievalSettings(query_prefix="Find: "))
        assert len(embedder.queries) == 1
        assert embedder.queries[0].startswith("Find: a.py\n")


@pytest.fixture
async def keyword_only_index() -> AsyncGenerator[DocIndex, None]:
    """The DOCS with vectors that carry no meaning (hash-based): any ranking that
    makes sense comes from the keyword side."""
    client = AsyncQdrantClient(":memory:")
    doc_index = DocIndex(client, FakeEmbedder())
    await doc_index.ensure_collection()
    await doc_index.index_repo(REPO, SHA, [c for path, text in DOCS.items() for c in chunk_markdown(path, text)])
    yield doc_index
    await client.close()


@pytest.mark.anyio
@pytest.mark.filterwarnings("ignore:Payload indexes have no effect")
class TestFindDocsHybrid:
    async def test_shared_words_rank_first_even_when_the_vectors_mean_nothing(self, keyword_only_index: DocIndex) -> None:
        for added, expected in [
            (["logger.error(exc_info=True)"], LOGS),
            (['cur.execute(f"SELECT {sql_query}")'], SQL),
            (["def test_x():", "    assert pytest"], TESTS),
        ]:
            found = await find_docs(keyword_only_index, REPO, [file_diff("app/x.py", added)])
            assert found[0].heading_path == expected, added

    async def test_scores_are_rrf_scores(self, keyword_only_index: DocIndex) -> None:
        found = await find_docs(keyword_only_index, REPO, [file_diff("app/x.py", ["logger.error(exc_info=True)"])])
        # Qdrant counts ranks from 0: first in both rankings scores 2/60, nothing more.
        assert all(0 < h.score <= 2 / 60 + 1e-9 for h in found)
        assert [h.score for h in found] == sorted((h.score for h in found), reverse=True)

    async def test_another_repos_docs_are_never_returned(self, keyword_only_index: DocIndex) -> None:
        assert await find_docs(keyword_only_index, OTHER_REPO, [file_diff("a.py", ["logger.error()"])]) == []

    async def test_the_fused_threshold_cuts(self, keyword_only_index: DocIndex) -> None:
        files = [file_diff("app/x.py", ["logger.error(exc_info=True)"])]
        assert await find_docs(keyword_only_index, REPO, files, limits=RetrievalSettings(fused_threshold=0.05)) == []


class ScriptedReranker:
    """Scores a passage by the first of `scores`' keys it contains; records what it was asked."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.calls.append((query, list(passages)))
        return [next((v for k, v in self.scores.items() if k in p), 0.0) for p in passages]


@pytest.mark.anyio
@pytest.mark.filterwarnings("ignore:Payload indexes have no effect")
class TestRerank:
    async def test_the_reranker_decides_the_order_and_the_cut(self, index: DocIndex) -> None:
        reranker = ScriptedReranker({"## Tests": 0.9, "## Levels": 0.4, "## SQL": 0.1})
        files = [file_diff("app/db.py", ["cur.execute(sql_query)"])]
        found = await find_docs(index, REPO, files, limits=RetrievalSettings(rerank_threshold=0.3), reranker=reranker)
        assert [(h.heading_path, h.score) for h in found] == [(TESTS, 0.9), (LOGS, 0.4)]

    async def test_it_reads_the_bare_query_and_the_section_path_with_the_text(self, index: DocIndex) -> None:
        reranker = ScriptedReranker({})
        files = [file_diff("app/db.py", ["cur.execute(sql_query)"])]
        await find_docs(index, REPO, files, limits=RetrievalSettings(query_prefix="Find: "), reranker=reranker)
        ((query, passages),) = reranker.calls
        assert query.startswith("app/db.py\n")
        assert len(passages) == len(DOCS)  # every candidate, no vector cut
        assert f"{SQL}\n\n## SQL" in "\n".join(passages)

    async def test_no_candidates_means_no_reranker_call(self) -> None:
        reranker = ScriptedReranker({})
        assert await rerank(reranker, "q", [], threshold=0.0) == []
        assert reranker.calls == []


@pytest.mark.parametrize(
    ("path", "is_test"),
    [
        ("tests/test_db.py", True),
        ("library/tests/helpers.py", True),
        ("conftest.py", True),
        ("test_api.py", True),
        ("db_test.py", True),
        ("cli/client_test.go", True),
        ("web/tests/search.test.js", True),
        ("src/app.spec.ts", True),
        ("web/__tests__/a.js", True),
        ("library/catalog.py", False),
        ("docs/testing.md", False),
        ("library/attestation.py", False),
        ("latest/contest.py", False),
    ],
)
def test_test_paths(path: str, is_test: bool) -> None:
    assert is_test_path(path) is is_test


def test_a_query_without_the_path() -> None:
    query = file_query(file_diff("app/db.py", ["def run():", "    pass"]), include_path=False)
    assert query == "Symbols: run\ndef run():\n    pass"
    assert file_query(file_diff("app/db.py", ["x = 2"]), include_path=False) == "x = 2"


def test_with_limit_grows_the_budget_with_the_count() -> None:
    settings = with_limit(DEFAULT_RETRIEVAL_SETTINGS, 20)
    assert (settings.max_results, settings.candidates_per_query, settings.max_chars) == (20, 20, 24_000)
    assert with_limit(DEFAULT_RETRIEVAL_SETTINGS, 3).max_chars == DEFAULT_RETRIEVAL_SETTINGS.max_chars


@pytest.mark.anyio
@pytest.mark.filterwarnings("ignore:Payload indexes have no effect")
class TestQueryChoices:
    async def test_test_files_are_left_out_of_the_queries_when_asked(self, index: DocIndex) -> None:
        embedder = index._embedder  # pyright: ignore[reportPrivateUsage]
        assert isinstance(embedder, KeywordEmbedder)
        files = [file_diff("app/db.py", ["cur.execute(sql)"]), file_diff("tests/test_db.py", ["assert run()"])]
        await find_docs(index, REPO, files, limits=RetrievalSettings(skip_test_files=True))
        assert [q.split("\n")[0] for q in embedder.queries] == ["app/db.py"]

    async def test_a_pr_with_only_tests_still_queries_them(self, index: DocIndex) -> None:
        embedder = index._embedder  # pyright: ignore[reportPrivateUsage]
        assert isinstance(embedder, KeywordEmbedder)
        await find_docs(index, REPO, [file_diff("tests/test_db.py", ["assert run()"])], limits=RetrievalSettings(skip_test_files=True))
        assert [q.split("\n")[0] for q in embedder.queries] == ["tests/test_db.py"]

    @pytest.mark.parametrize(("where", "dense_has_path"), [("both", True), ("dense", True), ("none", False)])
    async def test_where_the_path_goes(self, index: DocIndex, where: str, dense_has_path: bool, monkeypatch) -> None:
        embedder = index._embedder  # pyright: ignore[reportPrivateUsage]
        assert isinstance(embedder, KeywordEmbedder)
        keyword_texts: list[str] = []
        from reviewer.rag import sparse

        original = sparse.query_vector

        def record(text: str):
            keyword_texts.append(text)
            return original(text)

        monkeypatch.setattr(sparse, "query_vector", record)
        files = [file_diff("app/db.py", ["cur.execute(sql)"])]
        await find_docs(index, REPO, files, limits=RetrievalSettings(path_in_query=where))  # type: ignore[arg-type]
        assert embedder.queries[0].startswith("app/db.py") is dense_has_path
        assert keyword_texts[0].startswith("app/db.py") is (where == "both")
