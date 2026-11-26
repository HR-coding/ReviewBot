"""Parse a git unified diff (GitHub's `application/vnd.github.diff`) into typed objects.

Format references:
- GNU unified format: https://www.gnu.org/software/diffutils/manual/html_node/Detailed-Unified.html
- git patch headers:  https://git-scm.com/docs/git-diff#_generating_patch_text_with_p

The parser is a small state machine. Outside a hunk, lines are file headers.
Inside a hunk, the `@@ -a,b +c,d @@` counts say exactly how many old and new
lines follow, and the parser counts them down. That is how it tells a removed
line whose content starts with `--` (it appears as `---...`) from a real
`--- a/file` header: while counts remain, every line is hunk content.
"""

import re
from dataclasses import dataclass, field
from typing import Literal

LineKind = Literal["add", "del", "context"]
FileStatus = Literal["added", "deleted", "modified", "renamed", "copied"]

# Group 2 and 4 (the counts) are optional: a missing count means 1.
# Group 5 is the "section" text git appends (usually the enclosing function).
_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@ ?(.*)$")

# One quoted path ("a/\303\251.py") or one unquoted path, used for `diff --git` lines with quotes.
_QUOTED_PAIR = re.compile(r'^("(?:[^"\\]|\\.)*"|\S+) ("(?:[^"\\]|\\.)*"|\S+)$')

_C_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "\\": 92}


class DiffParseError(ValueError):
    """The diff text is malformed or truncated (e.g. a hunk has fewer lines than its header says)."""


@dataclass(frozen=True, slots=True)
class DiffLine:
    """One content line inside a hunk.

    `content` is the line without its leading `+`/`-`/space marker. It keeps a
    trailing `\\r` if the file uses CRLF line endings.
    `old_line` is None for added lines; `new_line` is None for removed lines.
    """

    kind: LineKind
    content: str
    old_line: int | None
    new_line: int | None


@dataclass(frozen=True, slots=True)
class Hunk:
    """One `@@ -old_start,old_count +new_start,new_count @@ section` block and its lines."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    section: str
    lines: list[DiffLine] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class FileDiff:
    """All changes to one file.

    `path` is the file's path after the change; for a deleted file it is the
    path it had before deletion. `old_path` is set only for renames and
    copies. Binary files, pure renames and mode-only changes have no hunks.
    `raw` is this file's exact slice of the input, from its `diff --git` line
    up to the next one, so joining the `raw` of some files gives a valid diff
    of just those files (used to send only the non-skipped files to the LLM).
    """

    path: str
    old_path: str | None
    status: FileStatus
    is_binary: bool
    hunks: list[Hunk] = field(default_factory=list)
    raw: str = ""

    def commentable_lines(self) -> set[int]:
        """New-file line numbers GitHub accepts an inline comment on (side RIGHT): added and context lines."""
        return {
            line.new_line
            for hunk in self.hunks
            for line in hunk.lines
            if line.kind != "del" and line.new_line is not None
        }

    @property
    def additions(self) -> int:
        return sum(1 for hunk in self.hunks for line in hunk.lines if line.kind == "add")

    @property
    def deletions(self) -> int:
        return sum(1 for hunk in self.hunks for line in hunk.lines if line.kind == "del")


@dataclass(slots=True)
class _FileBuilder:
    """Mutable state collected while reading one file's headers and hunks."""

    git_old: str | None = None  # paths guessed from the `diff --git` line (fallback only)
    git_new: str | None = None
    minus_path: str | None = None  # from `--- ` (None = /dev/null or not seen)
    plus_path: str | None = None  # from `+++ `
    saw_minus: bool = False
    saw_plus: bool = False
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    is_binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)

    def build(self, raw: str) -> FileDiff:
        old = self.rename_from or self.copy_from or (self.minus_path if self.saw_minus else self.git_old)
        new = self.rename_to or self.copy_to or (self.plus_path if self.saw_plus else self.git_new)

        added = self.new_file or (self.saw_minus and self.minus_path is None)
        deleted = self.deleted_file or (self.saw_plus and self.plus_path is None)

        status: FileStatus
        if added:
            status = "added"
        elif deleted:
            status = "deleted"
        elif self.copy_from is not None:
            status = "copied"
        elif self.rename_from is not None or (old is not None and new is not None and old != new):
            status = "renamed"
        else:
            status = "modified"

        path = old if status == "deleted" else new
        if path is None:
            path = new or old
        if path is None:
            raise DiffParseError("could not determine the file path")

        old_path = old if status in ("renamed", "copied") else None
        return FileDiff(path=path, old_path=old_path, status=status, is_binary=self.is_binary, hunks=self.hunks, raw=raw)


def parse_diff(text: str) -> list[FileDiff]:
    """Parse a whole multi-file git diff. Returns [] for an empty diff; raises DiffParseError if malformed."""
    ends_with_newline = text.endswith("\n")
    lines = text.split("\n")  # not splitlines(): that also splits on \r, \f,  inside content
    if lines and lines[-1] == "":
        lines.pop()  # the newline that terminates the last line

    files: list[FileDiff] = []
    current: _FileBuilder | None = None
    hunk: Hunk | None = None
    old_left = new_left = 0  # lines still expected in the current hunk
    old_no = new_no = 0  # next old / new line number
    file_start = 0  # index in `lines` of the current file's `diff --git` line

    def raw_slice(start: int, end: int) -> str:
        """lines[start:end] as the original text (every line keeps its "\\n", except an unterminated last one)."""
        chunk = "\n".join(lines[start:end])
        is_last = end == len(lines)
        return chunk + "\n" if (not is_last or ends_with_newline) else chunk

    for number, line in enumerate(lines, start=1):
        # Inside a hunk: every line is content until both counts reach zero.
        if hunk is not None and (old_left > 0 or new_left > 0):
            if line.startswith("\\"):  # "\ No newline at end of file": not a real line
                continue
            marker, content = line[:1], line[1:]
            if marker in (" ", "") and old_left > 0 and new_left > 0:
                # "" = a blank context line whose trailing space was stripped by some tool
                hunk.lines.append(DiffLine("context", content, old_no, new_no))
                old_no, new_no = old_no + 1, new_no + 1
                old_left, new_left = old_left - 1, new_left - 1
            elif marker == "-" and old_left > 0:
                hunk.lines.append(DiffLine("del", content, old_no, None))
                old_no, old_left = old_no + 1, old_left - 1
            elif marker == "+" and new_left > 0:
                hunk.lines.append(DiffLine("add", content, None, new_no))
                new_no, new_left = new_no + 1, new_left - 1
            else:
                raise DiffParseError(
                    f"line {number}: hunk ended early ({old_left} old / {new_left} new lines missing): {line[:80]!r}"
                )
            continue

        if line.startswith("diff --git "):
            if current is not None:
                files.append(current.build(raw_slice(file_start, number - 1)))
            current = _FileBuilder()
            file_start = number - 1
            current.git_old, current.git_new = _paths_from_git_line(line[len("diff --git ") :])
            hunk = None
            continue

        if current is None:
            if line.strip() == "":
                continue
            raise DiffParseError(f"line {number}: expected 'diff --git', got {line[:80]!r}")

        if line.startswith("@@"):
            match = _HUNK_HEADER.match(line)
            if match is None:
                raise DiffParseError(f"line {number}: bad hunk header {line[:80]!r}")
            old_start, new_start = int(match[1]), int(match[3])
            old_left = int(match[2]) if match[2] is not None else 1
            new_left = int(match[4]) if match[4] is not None else 1
            hunk = Hunk(old_start, old_left, new_start, new_left, match[5])
            current.hunks.append(hunk)
            old_no, new_no = old_start, new_start
            continue

        if hunk is not None:
            # After a finished hunk only another hunk, a new file or a no-newline marker may follow.
            if line.startswith("\\"):
                continue
            raise DiffParseError(f"line {number}: unexpected line after a complete hunk: {line[:80]!r}")

        # File headers (before the first hunk of this file).
        if line.startswith("--- "):
            current.saw_minus = True
            current.minus_path = _header_path(line[4:], "a/")
        elif line.startswith("+++ "):
            current.saw_plus = True
            current.plus_path = _header_path(line[4:], "b/")
        elif line.startswith("rename from "):
            current.rename_from = _unquote(line[len("rename from ") :])
        elif line.startswith("rename to "):
            current.rename_to = _unquote(line[len("rename to ") :])
        elif line.startswith("copy from "):
            current.copy_from = _unquote(line[len("copy from ") :])
        elif line.startswith("copy to "):
            current.copy_to = _unquote(line[len("copy to ") :])
        elif line.startswith("new file mode"):
            current.new_file = True
        elif line.startswith("deleted file mode"):
            current.deleted_file = True
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            current.is_binary = True
        # Anything else (index, similarity index, old/new mode, binary patch data) carries nothing we need.

    if hunk is not None and (old_left > 0 or new_left > 0):
        raise DiffParseError(f"diff is truncated: {old_left} old / {new_left} new lines missing in the last hunk")
    if current is not None:
        files.append(current.build(raw_slice(file_start, len(lines))))
    return files


def summarize_diff(diff: str) -> tuple[int, int, int]:
    """Count (files, additions, deletions) for the placeholder comment, using the real parser."""
    files = parse_diff(diff)
    return len(files), sum(f.additions for f in files), sum(f.deletions for f in files)


def _header_path(raw: str, prefix: str) -> str | None:
    """Path from a `--- ` / `+++ ` line; None for /dev/null.

    Git appends a TAB after an unquoted name that contains a space, so cut at the first tab.
    """
    if raw.startswith('"'):
        path = _unquote(raw)
    else:
        path = raw.split("\t", 1)[0]
    if path == "/dev/null":
        return None
    return path.removeprefix(prefix)


def _paths_from_git_line(rest: str) -> tuple[str | None, str | None]:
    """Best-effort (old, new) from `a/X b/Y`. Only a fallback: names with spaces make this line ambiguous."""
    if '"' in rest:
        match = _QUOTED_PAIR.match(rest)
        if match is None:
            return None, None
        return _unquote(match[1]).removeprefix("a/"), _unquote(match[2]).removeprefix("b/")

    # Unchanged name: "a/X b/X" is two equal halves around the middle space.
    mid = len(rest) // 2
    if len(rest) % 2 == 1 and rest[mid] == " " and rest[2:mid] == rest[mid + 3 :]:
        if rest.startswith("a/") and rest[mid + 1 :].startswith("b/"):
            return rest[2:mid], rest[mid + 3 :]

    old, sep, new = rest.rpartition(" b/")
    if not sep:
        return None, None
    return old.removeprefix("a/"), new


def _unquote(path: str) -> str:
    """Undo git's C-style quoting (core.quotePath): "a/\\303\\251.py" -> "a/é.py". Unquoted input is returned as is."""
    if not (len(path) >= 2 and path[0] == '"' and path[-1] == '"'):
        return path
    body, out, i = path[1:-1], bytearray(), 0
    while i < len(body):
        char = body[i]
        if char == "\\" and i + 1 < len(body):
            nxt = body[i + 1]
            if nxt in "01234567":
                out.append(int(body[i + 1 : i + 4], 8))
                i += 4
                continue
            if nxt in _C_ESCAPES:
                out.append(_C_ESCAPES[nxt])
                i += 2
                continue
        out.extend(char.encode())
        i += 1
    return out.decode("utf-8", errors="replace")
