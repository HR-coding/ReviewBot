"""Tests for splitting Markdown files into retrieval chunks."""

from textwrap import dedent

import pytest

from reviewer.rag.chunker import MAX_CHUNK_CHARS, Chunk, chunk_markdown


def md(text: str) -> str:
    return dedent(text).lstrip("\n")


def headings(chunks: list[Chunk]) -> list[tuple[str, ...]]:
    return [c.headings for c in chunks]


def assert_lines_match(source: str, chunks: list[Chunk]) -> None:
    """Every chunk's text is exactly its line range of the original file."""
    lines = source.replace("\r\n", "\n").split("\n")
    for chunk in chunks:
        assert chunk.text == "\n".join(lines[chunk.start_line - 1 : chunk.end_line])


class TestSections:
    """Which headings start a chunk, and the heading path each chunk keeps."""

    def test_empty_file_has_no_chunks(self) -> None:
        assert chunk_markdown("a.md", "") == []
        assert chunk_markdown("a.md", "\n  \n\n") == []

    def test_file_without_headings_is_one_chunk(self) -> None:
        chunks = chunk_markdown("a.md", "First paragraph.\n\nSecond paragraph.\n")
        assert headings(chunks) == [()]
        assert chunks[0].text == "First paragraph.\n\nSecond paragraph."

    def test_text_before_the_first_heading_is_its_own_chunk(self) -> None:
        chunks = chunk_markdown("a.md", md("""
            Intro text.

            # Guide

            Body.
        """))
        assert headings(chunks) == [(), ("Guide",)]
        assert chunks[0].text == "Intro text."

    def test_h2_nests_under_h1_and_h3_stays_inside(self) -> None:
        chunks = chunk_markdown("a.md", md("""
            # Security

            Overview.

            ## SQL

            Use parameters.

            ### Examples

            Bad and good.
        """))
        assert headings(chunks) == [("Security",), ("Security", "SQL")]
        assert "### Examples" in chunks[1].text
        assert "Bad and good." in chunks[1].text

    def test_a_new_h1_resets_the_path(self) -> None:
        chunks = chunk_markdown("a.md", md("""
            # One

            ## Inner

            Text.

            # Two

            ## Other

            Text.
        """))
        assert headings(chunks) == [("One", "Inner"), ("Two", "Other")]

    def test_h2_before_any_h1_has_a_one_level_path(self) -> None:
        chunks = chunk_markdown("a.md", "## Setup\n\nRun it.\n")
        assert headings(chunks) == [("Setup",)]

    def test_heading_with_nothing_under_it_is_dropped(self) -> None:
        chunks = chunk_markdown("a.md", md("""
            # Title

            ## Section

            Text.

            ## Empty
        """))
        assert headings(chunks) == [("Title", "Section")]

    def test_chunk_text_includes_its_heading_line(self) -> None:
        chunks = chunk_markdown("a.md", "## Setup\n\nRun it.\n")
        assert chunks[0].text == "## Setup\n\nRun it."

    def test_closing_hashes_are_not_part_of_the_title(self) -> None:
        chunks = chunk_markdown("a.md", "## Setup ##\n\nRun it.\n")
        assert headings(chunks) == [("Setup",)]


class TestMarkdownSyntax:
    """Things a line scanner would read as headings, and headings it would miss."""

    @pytest.mark.parametrize("fence", ["```", "~~~"])
    def test_hash_lines_inside_a_fence_are_not_headings(self, fence: str) -> None:
        source = f"## Example\n\n{fence}python\n# a comment\n## another\n{fence}\n"
        chunks = chunk_markdown("a.md", source)
        assert headings(chunks) == [("Example",)]
        assert "# a comment" in chunks[0].text

    def test_hash_lines_in_indented_code_are_not_headings(self) -> None:
        chunks = chunk_markdown("a.md", "## Example\n\n    # a comment\n    x = 1\n")
        assert headings(chunks) == [("Example",)]

    def test_hash_without_a_space_is_not_a_heading(self) -> None:
        chunks = chunk_markdown("a.md", "## Tags\n\n#hashtag text\n")
        assert headings(chunks) == [("Tags",)]

    def test_setext_headings_split(self) -> None:
        chunks = chunk_markdown("a.md", md("""
            Guide
            =====

            Intro.

            Install
            -------

            Steps.
        """))
        assert headings(chunks) == [("Guide",), ("Guide", "Install")]

    def test_headings_inside_lists_and_quotes_do_not_split(self) -> None:
        chunks = chunk_markdown("a.md", md("""
            ## Notes

            > # quoted

            - item

              # inside a list item
        """))
        assert headings(chunks) == [("Notes",)]


class TestFrontMatter:
    def test_front_matter_is_removed_and_line_numbers_still_match(self) -> None:
        source = md("""
            ---
            title: Guide
            tags: [a, b]
            ---
            # Guide

            Body.
        """)
        chunks = chunk_markdown("a.md", source)
        assert headings(chunks) == [("Guide",)]
        assert "title:" not in chunks[0].text
        assert chunks[0].start_line == 5
        assert_lines_match(source, chunks)

    def test_front_matter_may_end_with_three_dots(self) -> None:
        chunks = chunk_markdown("a.md", "---\ntitle: x\n...\nBody.\n")
        assert [c.text for c in chunks] == ["Body."]

    def test_unclosed_dashes_are_a_thematic_break_not_front_matter(self) -> None:
        chunks = chunk_markdown("a.md", "---\nText after a rule.\n")
        assert "Text after a rule." in chunks[0].text

    def test_dashes_after_line_one_are_not_front_matter(self) -> None:
        # A blank line before the closing dashes, so they are a rule, not a setext underline.
        chunks = chunk_markdown("a.md", "Intro.\n\n---\nkey: value\n\n---\n")
        assert [c.text for c in chunks] == ["Intro.\n\n---\nkey: value\n\n---"]


class TestLongSections:
    """Sections over max_chars are cut between blocks, never inside a fence."""

    @staticmethod
    def paragraphs(count: int, size: int) -> str:
        return "\n\n".join(f"P{i} " + "x" * size for i in range(count))

    def test_long_section_is_split_between_paragraphs(self) -> None:
        source = "## Rules\n\n" + self.paragraphs(6, 80) + "\n"
        chunks = chunk_markdown("a.md", source, max_chars=200)
        assert len(chunks) > 1
        assert all(len(c.text) <= 200 for c in chunks)
        assert all(c.headings == ("Rules",) for c in chunks)
        joined = "\n".join(c.text for c in chunks)
        assert [f"P{i} " in joined for i in range(6)] == [True] * 6
        assert joined.index("P0 ") < joined.index("P5 ")
        assert_lines_match(source, chunks)

    def test_oversized_fence_stays_whole(self) -> None:
        code = "\n".join(f"line_{i} = {i}" for i in range(40))
        source = f"## Big\n\nBefore.\n\n```python\n{code}\n```\n\nAfter.\n"
        chunks = chunk_markdown("a.md", source, max_chars=100)
        assert all(c.text.count("```") % 2 == 0 for c in chunks)
        assert any(code in c.text for c in chunks)
        assert_lines_match(source, chunks)

    def test_heading_is_never_a_chunk_on_its_own(self) -> None:
        source = "## Big\n\n" + "y" * 300 + "\n\nShort.\n"
        chunks = chunk_markdown("a.md", source, max_chars=100)
        assert all(c.text.strip() != "## Big" for c in chunks)
        assert chunks[0].text.startswith("## Big\n\n" + "y" * 300)

    def test_short_sections_are_not_split(self) -> None:
        chunks = chunk_markdown("a.md", "## A\n\n" + self.paragraphs(3, 50) + "\n")
        assert len(chunks) == 1
        assert MAX_CHUNK_CHARS > len(chunks[0].text)

    def test_max_chars_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            chunk_markdown("a.md", "text", max_chars=0)


class TestChunkFields:
    def test_line_numbers_are_one_based_and_inclusive(self) -> None:
        source = "Intro.\n\n# A\n\nBody line.\nMore.\n"
        chunks = chunk_markdown("a.md", source)
        assert [(c.start_line, c.end_line) for c in chunks] == [(1, 1), (3, 6)]
        assert_lines_match(source, chunks)

    def test_windows_line_endings(self) -> None:
        source = "# A\r\n\r\nBody.\r\n\r\n## B\r\n\r\nMore.\r\n"
        chunks = chunk_markdown("a.md", source)
        assert headings(chunks) == [("A",), ("A", "B")]
        assert all("\r" not in c.text for c in chunks)
        assert_lines_match(source, chunks)

    def test_embed_text_starts_with_the_path_and_headings(self) -> None:
        chunks = chunk_markdown("docs/security.md", "# Security\n\n## SQL\n\nUse parameters.\n")
        assert chunks[0].heading_path == "docs/security.md > Security > SQL"
        assert chunks[0].embed_text == "docs/security.md > Security > SQL\n\n## SQL\n\nUse parameters."

    def test_preamble_heading_path_is_just_the_file(self) -> None:
        chunks = chunk_markdown("README.md", "Intro.\n")
        assert chunks[0].heading_path == "README.md"
