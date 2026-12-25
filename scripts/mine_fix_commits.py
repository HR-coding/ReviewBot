"""Find bug-fix commits in local clones, as candidate cases for the large review eval.

    uv run python scripts/mine_fix_commits.py data/eval-repos/* --out .claude/evals/large/candidates.jsonl

A candidate is a non-merge commit whose message reads like a fix and whose
source changes (tests, docs and vendored files left out) are small: 1-2 files
and at most --max-lines changed lines. The commit may change tests too; the
case diff later leaves them out. Security fixes (CVE, GHSA, "vulnerability" …)
are marked, since they are rare and the eval wants enough of them.
Each clone's folder name is owner_name (as `git clone` into data/eval-repos makes it).
"""

import argparse
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

from reviewer.diff.filters import VENDORED_DIRS
from reviewer.rag.retrieve import is_test_path

LANGUAGES = {
    ".py": "python",
    ".go": "go",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
}
FIX = re.compile(r"\b(fix(e[sd])?|bug|cve-\d|ghsa-|security|vulnerab|race|leak|deadlock|panic|crash|incorrect|wrong|off[- ]by[- ]one|regression|prevent|avoid|handle)", re.I)
SECURITY = re.compile(r"\b(cve-\d|ghsa-|security|vulnerab|xss|injection|travers|ssrf|redos|prototype pollution|smuggl|open redirect|crlf)", re.I)
NOT_A_FIX = re.compile(r"\b(typo|docs?|readme|changelog|lint|format(ting)?|bump|deps?|dependabot|ci|revert|release|version|type hints?|typing|mypy|deprecat)\b", re.I)
SEP = "\x1e"


@dataclass
class Candidate:
    repo: str
    sha: str
    parent: str
    language: str
    subject: str
    body: str
    files: list[str]
    lines: int
    security: bool
    date: str


def source_language(path: str) -> str | None:
    p = PurePosixPath(path)
    if is_test_path(path) or any(part in VENDORED_DIRS or part in {"docs", "examples", "benchmarks", "scripts"} for part in p.parts[:-1]):
        return None
    if p.name.endswith((".d.ts", ".min.js")):
        return None
    return LANGUAGES.get(p.suffix)


def mine(clone: Path, *, max_lines: int, max_files: int, since: str) -> list[Candidate]:
    repo = clone.name.replace("_", "/", 1)
    log = subprocess.run(
        ["git", "-C", str(clone), "log", "--no-merges", f"--since={since}", f"--format={SEP}%H %P%x00%cs%x00%s%x00%b%x00", "--numstat"],
        check=True, capture_output=True, text=True, errors="replace",
    ).stdout
    found = []
    for entry in log.split(SEP)[1:]:
        header, _, stats = entry.rpartition("\x00")
        shas, date, subject, body = header.split("\x00", 3)
        hashes = shas.split()
        if len(hashes) != 2:
            continue
        text = f"{subject}\n{body}"
        security = bool(SECURITY.search(text))
        if not security and (not FIX.search(subject) or NOT_A_FIX.search(subject)):
            continue
        files, lines, languages = [], 0, set()
        for row in stats.strip().splitlines():
            added, deleted, path = row.split("\t", 2)
            language = source_language(path)
            if language is None:
                continue
            if added == "-":  # binary
                files = []
                break
            files.append(path)
            lines += int(added) + int(deleted)
            languages.add(language)
        if not files or len(files) > max_files or not 2 <= lines <= max_lines or len(languages) != 1:
            continue
        found.append(Candidate(repo, hashes[0], hashes[1], languages.pop(), subject, body.strip()[:1500], files, lines, security, date))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clones", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-lines", type=int, default=40)
    parser.add_argument("--max-files", type=int, default=2)
    parser.add_argument("--since", default="2016-01-01")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with args.out.open("w") as out:
        for clone in args.clones:
            candidates = mine(clone, max_lines=args.max_lines, max_files=args.max_files, since=args.since)
            security = sum(c.security for c in candidates)
            print(f"{clone.name}: {len(candidates)} candidates ({security} security)")
            for c in candidates:
                out.write(json.dumps(asdict(c)) + "\n")
            total += len(candidates)
    print(f"{total} candidates -> {args.out}")


if __name__ == "__main__":
    main()
