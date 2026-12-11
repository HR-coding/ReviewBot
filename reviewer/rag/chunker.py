"""Split a Markdown file into chunks for the retrieval index.

The corpus is every .md file of the reviewed repo, so the input is whatever
people wrote: no fixed format. Markdown is parsed with markdown-it-py (CommonMark),
not with regexes, because the cases a line scanner gets wrong are common in real
docs: `# comment` lines inside ``` or ~~~ fences and indented code, setext
headings (a line underlined with === or ---), and headings inside lists or quotes.

Rules:
- H1 and H2 headings start a new chunk; H3 and deeper stay inside their section.
  Only top-level headings count: a `#` line inside a list item or a quote does not.
- Each chunk keeps its heading path: an H1 resets it, an H2 nests under the last H1.
- Text before the first heading is a chunk with an empty heading path.
- A section with nothing under its heading (a title directly followed by an H2)
  is dropped; its text still appears in the heading path of the chunks below it.
- A section longer than `max_chars` is split between top-level blocks (paragraphs,
  lists, fences, tables), so a cut never falls inside a code fence. A single
  block longer than `max_chars` stays whole.
- YAML front matter is removed: CommonMark would read it as a heading.

The text that gets embedded is prefixed with the file path and heading path
(`Chunk.embed_text`); the stored `text` stays clean for the prompt.
"""

from dataclasses import dataclass

from markdown_it import MarkdownIt
from markdown_it.token import Token

# bge-small-en-v1.5 reads at most 512 tokens and drops the rest without warning.
# 1,500 characters stays under that for English prose and most code.
MAX_CHUNK_CHARS = 1500

SPLIT_LEVELS = frozenset({"h1", "h2"})
FRONT_MATTER_FENCE = "---"
FRONT_MATTER_ENDS = frozenset({"---", "..."})

_markdown = MarkdownIt("commonmark")


@dataclass(frozen=True, slots=True)
class Chunk:
    """One searchable piece of a Markdown file."""

    path: str
    headings: tuple[str, ...]
    text: str
    start_line: int  # 1-based, inclusive, in the original file
    end_line: int

    @property
    def heading_path(self) -> str:
        """`docs/security.md > Security > SQL injection`."""
        return " > ".join((self.path, *self.headings))

    @property
    def embed_text(self) -> str:
        """What the embedding model reads: where the text comes from, then the text."""
        return f"{self.heading_path}\n\n{self.text}"


@dataclass(frozen=True, slots=True)
class _Block:
    """A top-level Markdown block, as 0-based line numbers [start, end)."""

    start: int
    end: int
    heading: str | None  # "h1" or "h2" when this block starts a chunk
    title: str = ""


def chunk_markdown(path: str, source: str, *, max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    """Split one Markdown file into chunks, in file order."""
    if max_chars < 1:
        raise ValueError(f"max_chars must be at least 1, got {max_chars}")
    lines = _without_front_matter(source.replace("\r\n", "\n").replace("\r", "\n").split("\n"))
    blocks = _top_level_blocks(_markdown.parse("\n".join(lines)))

    chunks: list[Chunk] = []
    h1: str | None = None
    headings: tuple[str, ...] = ()
    section: list[_Block] = []

    def flush() -> None:
        body = [b for b in section if b.heading is None]
        if not body:  # nothing under the heading (or an empty preamble)
            return
        for piece in _pack(section, lines, max_chars):
            chunks.append(
                Chunk(
                    path=path,
                    headings=headings,
                    text=_text(lines, piece[0].start, piece[-1].end),
                    start_line=piece[0].start + 1,
                    end_line=piece[-1].end,
                )
            )

    for block in blocks:
        if block.heading is None:
            section.append(block)
            continue
        flush()
        if block.heading == "h1":
            h1 = block.title
            headings = (h1,)
        else:
            headings = (h1, block.title) if h1 is not None else (block.title,)
        section = [block]
    flush()
    return chunks


def _without_front_matter(lines: list[str]) -> list[str]:
    """Blank out a leading `---` … `---` block. Blanking keeps line numbers right."""
    if not lines or lines[0].rstrip() != FRONT_MATTER_FENCE:
        return lines
    for end, line in enumerate(lines[1:], start=1):
        if line.rstrip() in FRONT_MATTER_ENDS:
            return [""] * (end + 1) + lines[end + 1 :]
    return lines  # no closing line: a thematic break, not front matter


def _top_level_blocks(tokens: list[Token]) -> list[_Block]:
    """The level-0 blocks of a token stream, with their line ranges."""
    blocks: list[_Block] = []
    for index, token in enumerate(tokens):
        if token.level != 0 or token.map is None:
            continue  # nested tokens, and closing tokens (which have no map)
        start, end = token.map
        if token.type == "heading_open" and token.tag in SPLIT_LEVELS:
            title = tokens[index + 1].content.strip()  # the inline token after heading_open
            blocks.append(_Block(start, end, token.tag, title))
        else:
            blocks.append(_Block(start, end, None))
    return blocks


def _pack(section: list[_Block], lines: list[str], max_chars: int) -> list[list[_Block]]:
    """Group a section's blocks into pieces of at most max_chars (one big block stays whole)."""
    pieces: list[list[_Block]] = []
    current: list[_Block] = []
    for block in section:
        if current and len(_text(lines, current[0].start, block.end)) > max_chars:
            pieces.append(current)
            current = []
        current.append(block)
    if current:
        pieces.append(current)
    # A heading alone in the first piece (its first body block was too big to join)
    # would make a chunk with no content: move it into the next piece instead.
    if len(pieces) > 1 and all(b.heading is not None for b in pieces[0]):
        pieces[1] = pieces[0] + pieces[1]
        pieces.pop(0)
    return pieces


def _text(lines: list[str], start: int, end: int) -> str:
    return "\n".join(lines[start:end]).strip("\n")
