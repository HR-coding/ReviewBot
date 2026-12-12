"""Tests for reviewer/diff/parser.py, against diffs made by REAL git.

Fixtures live in tests/fixtures/diffs/ and come from scripts/make_diff_fixtures.sh
(plus 99_pr1_stats.diff, PR #1's diff from the GitHub API). Never hand-write a
diff: a wrong `@@` count is easy to type and makes the test prove nothing.

Two kinds of tests:
- TestAgainstGit: one parametrized check over EVERY fixture, using git's own
  `--numstat` as the oracle (file count, + and - per file).
- One class per behaviour (statuses, line numbers, tricky content, paths, errors),
  pinning the exact values for one fixture each.
"""

from pathlib import Path

import pytest

from reviewer.diff.parser import DiffLine, DiffParseError, FileDiff, parse_diff

DIFFS_DIR = Path(__file__).parent / "fixtures" / "diffs"
ALL_DIFFS = sorted(DIFFS_DIR.glob("*.diff"))


def read_diff(name: str) -> str:
    """Fixture text exactly as stored, CRLF included (httpx's .text keeps it too).

    Bytes + decode, not read_text(): text mode would turn "\\r\\n" into "\\n"
    (read_text only takes newline= from Python 3.13).
    """
    return (DIFFS_DIR / f"{name}.diff").read_bytes().decode("utf-8")


def only_file(name: str) -> FileDiff:
    """Parse a single-file fixture and return its one FileDiff."""
    files = parse_diff(read_diff(name))
    assert len(files) == 1, f"{name} should hold exactly one file, got {len(files)}"
    return files[0]


def all_lines(file: FileDiff) -> list[DiffLine]:
    return [line for hunk in file.hunks for line in hunk.lines]


def totals(diff: str) -> tuple[int, int, int]:
    """(files, additions, deletions) as the parser counts them."""
    files = parse_diff(diff)
    return len(files), sum(f.additions for f in files), sum(f.deletions for f in files)


def numstat_totals(name: str) -> tuple[int, int, int]:
    """(files, additions, deletions) from git's --numstat ("-" = binary = 0)."""
    rows = (DIFFS_DIR / f"{name}.numstat").read_text().splitlines()
    adds = dels = 0
    for row in rows:
        plus, minus, _path = row.split("\t", 2)
        adds += 0 if plus == "-" else int(plus)
        dels += 0 if minus == "-" else int(minus)
    return len(rows), adds, dels


class TestAgainstGit:
    """Every fixture: the parser's counts equal git's own --numstat."""

    def test_fixtures_exist(self):
        # Guards the parametrize below: an empty glob would run zero tests and "pass".
        assert len(ALL_DIFFS) >= 15

    @pytest.mark.parametrize(
        "name",
        [p.stem for p in ALL_DIFFS if (DIFFS_DIR / f"{p.stem}.numstat").exists()],
    )
    def test_counts_match_numstat(self, name):
        assert totals(read_diff(name)) == numstat_totals(name)

    @pytest.mark.parametrize("name", [p.stem for p in ALL_DIFFS])
    def test_raw_slices_rebuild_the_diff_exactly(self, name):
        # Joining every file's `raw` gives back the input byte for byte, so
        # joining a SUBSET (the non-skipped files) is a valid diff of those files.
        text = read_diff(name)
        assert "".join(f.raw for f in parse_diff(text)) == text

    def test_raw_slice_of_one_file_parses_on_its_own(self):
        calc = next(f for f in parse_diff(read_diff("16_multi_file")) if f.path == "calc.py")
        assert calc.raw.startswith("diff --git a/calc.py b/calc.py\n")
        (again,) = parse_diff(calc.raw)
        assert (again.path, again.additions, again.deletions) == ("calc.py", 2, 1)

    def test_raw_without_a_final_newline(self):
        text = read_diff("09_single_line_counts").rstrip("\n")
        (f,) = parse_diff(text)
        assert f.raw == text

    @pytest.mark.parametrize("name", [p.stem for p in ALL_DIFFS])
    def test_line_numbers_are_consistent(self, name):
        # Invariants for any hunk: numbers run consecutively from the header's
        # start, and the counts in the header match the lines parsed.
        for file in parse_diff(read_diff(name)):
            for hunk in file.hunks:
                old = [line.old_line for line in hunk.lines if line.kind != "add"]
                new = [line.new_line for line in hunk.lines if line.kind != "del"]
                assert old == list(range(hunk.old_start, hunk.old_start + hunk.old_count))
                assert new == list(range(hunk.new_start, hunk.new_start + hunk.new_count))


class TestFileStatus:
    """status / path / old_path / is_binary for each kind of change."""

    def test_modified(self):
        f = only_file("01_modified_one_line")
        assert (f.status, f.path, f.old_path, f.is_binary) == ("modified", "f.txt", None, False)

    def test_added_file_has_no_old_lines(self):
        f = only_file("02_added_file")
        assert (f.status, f.path, f.old_path) == ("added", "new.py", None)
        assert all(line.kind == "add" and line.old_line is None for line in all_lines(f))
        assert f.commentable_lines() == {1, 2}

    def test_deleted_file_keeps_its_old_path_and_has_nothing_to_comment_on(self):
        f = only_file("03_deleted_file")
        assert (f.status, f.path, f.old_path) == ("deleted", "gone.txt", None)
        assert f.deletions == 2
        assert f.commentable_lines() == set()

    def test_pure_rename_has_no_hunks(self):
        f = only_file("04_pure_rename")
        assert (f.status, f.path, f.old_path) == ("renamed", "new.txt", "old.txt")
        assert f.hunks == []

    def test_rename_with_edit_has_hunks(self):
        f = only_file("05_rename_with_edit")
        assert (f.status, f.path, f.old_path) == ("renamed", "big2.txt", "big.txt")
        assert (f.additions, f.deletions) == (1, 1)
        assert f.commentable_lines() == set(range(12, 19))  # 3 lines of context each side of line 15

    def test_binary_has_no_hunks(self):
        f = only_file("06_binary")
        assert (f.status, f.path, f.is_binary, f.hunks) == ("modified", "img.png", True, [])

    def test_mode_change_only_has_no_hunks(self):
        f = only_file("07_mode_change")
        assert (f.status, f.path, f.hunks) == ("modified", "run.sh", [])

    def test_copy(self):
        f = only_file("17_copy")
        assert (f.status, f.path, f.old_path) == ("copied", "copy.txt", "orig.txt")
        assert f.additions == 1

    def test_multi_file_keeps_order_and_statuses(self):
        files = parse_diff(read_diff("16_multi_file"))
        assert [(f.path, f.status) for f in files] == [
            ("added.py", "added"),
            ("calc.py", "modified"),
            ("gone.txt", "deleted"),
        ]


class TestHunks:
    """Header parsing and line-number arithmetic."""

    def test_two_hunks_restart_numbering_from_each_header(self):
        f = only_file("08_two_hunks")
        first, second = f.hunks
        assert (first.old_start, first.old_count, first.new_start, first.new_count) == (1, 6, 1, 6)
        assert (second.old_start, second.old_count, second.new_start, second.new_count) == (15, 6, 15, 7)
        # Exact numbers in the second hunk: the "-n = 14" line is old 18; the two
        # added lines are new 18 and 19, so the trailing context shifts by one.
        assert [(line.kind, line.content, line.old_line, line.new_line) for line in second.lines] == [
            ("context", "    k = 11", 15, 15),
            ("context", "    l = 12", 16, 16),
            ("context", "    m = 13", 17, 17),
            ("del", "    n = 14", 18, None),
            ("add", "    n = 140", None, 18),
            ("add", "    extra = True", None, 19),
            ("context", "    o = 15", 19, 20),
            ("context", "    return o", 20, 21),
        ]

    def test_section_text_after_the_header_is_captured(self):
        first, second = only_file("08_two_hunks").hunks
        assert first.section == ""
        assert second.section == "def second():"

    def test_commentable_lines_are_added_and_context_new_lines(self):
        f = only_file("08_two_hunks")
        # Hunk 1: new 1-6. Hunk 2: new 15-21. Never a removed line's number.
        assert f.commentable_lines() == set(range(1, 7)) | set(range(15, 22))

    def test_missing_count_means_one(self):
        # "@@ -1 +1 @@"
        (hunk,) = only_file("09_single_line_counts").hunks
        assert (hunk.old_start, hunk.old_count, hunk.new_start, hunk.new_count) == (1, 1, 1, 1)

    def test_new_file_header_is_zero_zero(self):
        # "@@ -0,0 +1,2 @@"
        (hunk,) = only_file("02_added_file").hunks
        assert (hunk.old_start, hunk.old_count, hunk.new_start, hunk.new_count) == (0, 0, 1, 2)


class TestTrickyContent:
    """Content lines that look like something else."""

    def test_content_starting_with_dashes_or_pluses_is_not_a_header(self):
        # "--- drop index" is a REMOVED line "-- drop index", and "+++i" an added "++i".
        f = only_file("11_dashdash_and_plusplus_content")
        assert [(line.kind, line.content) for line in all_lines(f)] == [
            ("context", "SELECT 1;"),
            ("del", "-- drop index"),
            ("add", "++i"),
            ("context", "SELECT 2;"),
        ]
        assert f.path == "q.sql"  # not overwritten by the "---"/"+++" lookalikes

    def test_no_newline_marker_is_not_a_line(self):
        f = only_file("10_no_newline_at_eof")
        assert [(line.kind, line.content) for line in all_lines(f)] == [
            ("context", "first"),
            ("del", "last"),
            ("add", "last changed"),
        ]

    def test_blank_context_line(self):
        f = only_file("14_blank_context_line")
        assert [(line.kind, line.content, line.new_line) for line in all_lines(f)] == [
            ("context", "a", 1),
            ("context", "", 2),
            ("del", "b", None),
            ("add", "B", 3),
        ]

    def test_blank_context_line_with_its_space_stripped(self):
        # Some tools (editors, copy-paste) strip the lone space, leaving "".
        stripped = read_diff("14_blank_context_line").replace("\n \n", "\n\n")
        (f,) = parse_diff(stripped)
        assert all_lines(f)[1] == DiffLine("context", "", 2, 2)

    def test_crlf_content_keeps_the_carriage_return(self):
        f = only_file("15_crlf")
        assert [line.content for line in all_lines(f)] == ["win\r", "line\r"]


class TestPaths:
    def test_path_with_space_ignores_gits_trailing_tab(self):
        f = only_file("12_path_with_space")
        assert (f.path, f.status) == ("my file.txt", "modified")

    def test_quoted_unicode_path_is_decoded(self):
        f = only_file("13_quoted_unicode_path")
        assert (f.path, f.status) == ("é.txt", "modified")


class TestRealGitHubDiff:
    def test_pr1_stats(self):
        # PR #1 on the sandbox repo, exactly as GitHub's API returned it.
        f = only_file("99_pr1_stats")
        assert (f.path, f.status, f.additions, f.deletions) == ("stats.py", "added", 37, 0)
        assert f.commentable_lines() == set(range(1, 38))


class TestErrors:
    """Malformed input raises DiffParseError instead of returning wrong numbers."""

    def test_empty_diff(self):
        assert parse_diff("") == []

    def test_truncated_diff(self):
        # Cut off the last line of a hunk that promised more.
        text = read_diff("08_two_hunks").rstrip("\n").rsplit("\n", 1)[0] + "\n"
        with pytest.raises(DiffParseError, match="truncated"):
            parse_diff(text)

    def test_hunk_shorter_than_its_header(self):
        # Header says 2 old lines but the next file starts after 1: the old
        # line-counter would have missed this and run into the next file.
        text = read_diff("01_modified_one_line").replace("@@ -1,3 +1,3 @@", "@@ -1,4 +1,4 @@")
        text += read_diff("09_single_line_counts")
        with pytest.raises(DiffParseError, match="hunk ended early"):
            parse_diff(text)

    def test_extra_line_after_a_complete_hunk(self):
        text = read_diff("09_single_line_counts") + "+sneaky extra line\n"
        with pytest.raises(DiffParseError, match="after a complete hunk"):
            parse_diff(text)

    def test_bad_hunk_header(self):
        text = read_diff("09_single_line_counts").replace("@@ -1 +1 @@", "@@ -x +1 @@")
        with pytest.raises(DiffParseError, match="bad hunk header"):
            parse_diff(text)

    def test_text_before_the_first_file(self):
        with pytest.raises(DiffParseError, match="expected 'diff --git'"):
            parse_diff("hello\n" + read_diff("01_modified_one_line"))
