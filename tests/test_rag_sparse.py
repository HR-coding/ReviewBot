"""Tests for the keyword (BM25) side of hybrid search."""

import pytest

from reviewer.rag.sparse import B, K1, average_length, document_vector, query_vector, token_id, tokenize


class TestTokenize:
    @pytest.mark.parametrize(
        ("text", "tokens"),
        [
            ("search_by_author", ["search_by_author", "search", "author"]),
            ("item.innerHTML = x", ["item", "innerhtml", "inner", "html"]),
            ("parseHTTPResponse", ["parsehttpresponse", "parse", "http", "response"]),
            ("http.Get(c.BaseURL)", ["http", "get", "baseurl", "base", "url"]),
            ("except: pass", ["except", "pass"]),
        ],
    )
    def test_identifiers_and_their_parts(self, text: str, tokens: list[str]) -> None:
        assert tokenize(text) == tokens

    def test_stopwords_numbers_and_single_letters_are_dropped(self) -> None:
        assert tokenize("def f(self, x): return 42 if the x is None") == []

    def test_sql_keywords_are_kept(self) -> None:
        assert tokenize('conn.execute(f"UPDATE members SET email WHERE id")') == [
            "conn", "execute", "update", "members", "set", "email", "where", "id",
        ]  # fmt: skip

    def test_docs_and_code_meet_on_the_same_tokens(self) -> None:
        assert "innerhtml" in tokenize("Never assign untrusted text to innerHTML.")
        assert "innerhtml" in tokenize("el.innerHTML = name;")


class TestVectors:
    def test_token_ids_are_stable(self) -> None:
        assert token_id("execute") == token_id("execute") != token_id("executes")
        assert 0 <= token_id("execute") < 2**32

    def test_a_query_counts_each_token_once(self) -> None:
        vector = query_vector("sql sql sql logger")
        assert sorted(vector.indices) == vector.indices
        assert vector.values == [1.0, 1.0]

    def test_document_weights_follow_bm25_term_frequency(self) -> None:
        vector = document_vector("sql sql logger", average_length=3.0)
        weights = dict(zip(vector.indices, vector.values, strict=True))
        # length 3 == average, so the length norm is K1 exactly.
        assert weights[token_id("sql")] == pytest.approx(2 * (K1 + 1) / (2 + K1))
        assert weights[token_id("logger")] == pytest.approx(1 * (K1 + 1) / (1 + K1))

    def test_repeats_help_less_and_less(self) -> None:
        def weight(n: int) -> float:
            return document_vector("sql " * n, average_length=float(n)).values[0]

        assert weight(1) < weight(2) < weight(8) < K1 + 1

    def test_longer_chunks_weigh_a_word_less(self) -> None:
        short = document_vector("sql logger", average_length=4.0).values
        long = document_vector("sql logger alpha beta gamma delta epsilon zeta", average_length=4.0)
        weights = dict(zip(long.indices, long.values, strict=True))
        assert weights[token_id("sql")] < min(short)
        assert B > 0

    def test_average_length(self) -> None:
        assert average_length(["sql logger", "sql"]) == 1.5
        assert average_length([]) == 0.0

    def test_empty_text_gives_an_empty_vector(self) -> None:
        assert document_vector("", average_length=0.0).indices == []
