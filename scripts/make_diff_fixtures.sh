#!/usr/bin/env bash
# Regenerate tests/fixtures/diffs/*.diff (+ .numstat) from REAL git, one throwaway repo per case.
#
#   bash scripts/make_diff_fixtures.sh
#
# Each case commits a "before" state, applies a change, and saves
#   NN_name.diff     = git diff --cached   (what the parser reads)
#   NN_name.numstat  = git diff --cached --numstat   (git's own counts: the test oracle)
# The user's global/system git config is ignored so the output is the same on every machine.
# 99_pr1_stats.diff is not made here: it is PR #1's real diff from the GitHub API:
#   gh api -H "Accept: application/vnd.github.diff" repos/HR-coding/pr-reviewer-sandbox/pulls/1
set -euo pipefail

OUT="$(cd "$(dirname "$0")/.." && pwd)/tests/fixtures/diffs"
mkdir -p "$OUT"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t

# case NAME 'shell that creates the before state' 'shell that makes the change' [extra git diff flags]
case_() {
    local name="$1" before="$2" change="$3" flags="${4:-}"
    local repo="$WORK/$name"
    mkdir -p "$repo" && cd "$repo"
    git init -q
    eval "$before"
    git add -A && git commit -q --allow-empty -m before
    eval "$change"
    git add -A
    # shellcheck disable=SC2086
    git diff --cached --no-color -M $flags > "$OUT/$name.diff"
    # shellcheck disable=SC2086
    git diff --cached --numstat -M $flags > "$OUT/$name.numstat"
    cd "$WORK"
}

case_ 01_modified_one_line \
    'printf "a\nb\nc\n" > f.txt' \
    'printf "a\nB\nc\n" > f.txt'

case_ 02_added_file \
    ':' \
    'printf "def mean(xs):\n    return sum(xs) / len(xs)\n" > new.py'

case_ 03_deleted_file \
    'printf "old\ncontent\n" > gone.txt' \
    'git rm -q gone.txt'

case_ 04_pure_rename \
    'printf "x\ny\nz\n" > old.txt' \
    'git mv old.txt new.txt'

case_ 05_rename_with_edit \
    'seq 1 30 > big.txt' \
    'git mv big.txt big2.txt && sed -i "s/^15$/fifteen/" big2.txt'

case_ 06_binary \
    'printf "\x89PNG\x00\x01" > img.png' \
    'printf "\x89PNG\x00\x02" > img.png'

case_ 07_mode_change \
    'printf "echo hi\n" > run.sh' \
    'chmod +x run.sh'

# Two hunks far apart; the second gets a "section" (the enclosing def) after @@.
case_ 08_two_hunks \
    'printf "def first():\n    a = 1\n    b = 2\n    c = 3\n    d = 4\n    e = 5\n    f = 6\n    g = 7\n    h = 8\n    i = 9\n    j = 10\n\n\ndef second():\n    k = 11\n    l = 12\n    m = 13\n    n = 14\n    o = 15\n    return o\n" > m.py' \
    'sed -i "s/    b = 2/    b = 20/; s/    n = 14/    n = 140\n    extra = True/" m.py'

# A one-line file: git omits the counts → "@@ -1 +1 @@".
case_ 09_single_line_counts \
    'printf "only\n" > one.txt' \
    'printf "ONLY\n" > one.txt'

case_ 10_no_newline_at_eof \
    'printf "first\nlast" > nonl.txt' \
    'printf "first\nlast changed" > nonl.txt'

# Removed content "-- drop index" shows up as "--- drop index"; added "++i" as "+++i".
case_ 11_dashdash_and_plusplus_content \
    'printf "SELECT 1;\n-- drop index\nSELECT 2;\n" > q.sql' \
    'printf "SELECT 1;\n++i\nSELECT 2;\n" > q.sql'

case_ 12_path_with_space \
    'printf "s\n" > "my file.txt"' \
    'printf "s2\n" > "my file.txt"'

# core.quotePath (on by default) prints non-ASCII names quoted with octal escapes.
case_ 13_quoted_unicode_path \
    'printf "u\n" > "é.txt"' \
    'printf "u2\n" > "é.txt"'

# A blank line as context: git prints it as a single space.
case_ 14_blank_context_line \
    'printf "a\n\nb\n" > blank.txt' \
    'printf "a\n\nB\n" > blank.txt'

case_ 15_crlf \
    ':' \
    'printf "win\r\nline\r\n" > crlf.txt'

case_ 16_multi_file \
    'printf "def add(a, b):\n    return a+b\n" > calc.py; printf "keep\n" > gone.txt' \
    'printf "def add(a, b):\n    return a + b\n\n" > calc.py; git rm -q gone.txt; printf "x = 1\n" > added.py'

case_ 17_copy \
    'seq 1 20 > orig.txt' \
    'cp orig.txt copy.txt && echo 21 >> copy.txt' \
    '-C --find-copies-harder'

echo "wrote $(ls "$OUT"/*.diff | wc -l) diffs to $OUT"
