"""Regenerate tests/fixtures/junit/*.xml by running small tests in the real sandbox container.

    uv run python scripts/make_junit_fixtures.py

Needs docker and the pr-reviewer-runner image. The fixtures are pytest's real
output, so the parser is tested against what it will actually receive.
"""

import asyncio
import tempfile
from pathlib import Path

from reviewer.sandbox.docker_helpers import remove_tree
from reviewer.sandbox.run_repro_test import prepare_check_dirs, run_test

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "junit"

# The "PR": an off-by-one, and a function that trips its own internal assert.
PR_FILES = {
    "stats.py": (
        "def moving_average(values, window):\n"
        "    return [sum(values[i:i + window]) / window for i in range(len(values) - window)]\n"
        "\n"
        "def checked_mean(values):\n"
        "    assert values, 'values must not be empty'\n"
        "    return sum(values) / len(values)\n"
    ),
}

CASES = {
    "passed": """
from stats import moving_average
def test_first_window():
    assert moving_average([1.0, 2.0, 3.0, 4.0], 2)[0] == 1.5
""",
    "assertion_failed": """
from stats import moving_average
def test_includes_the_last_window():
    assert moving_average([1.0, 2.0, 3.0, 4.0], 2) == [1.5, 2.5, 3.5]
""",
    "assert_in_pr_code": """
from stats import checked_mean
def test_empty_mean_is_zero():
    assert checked_mean([]) == 0
""",
    "all_skipped": """
import pytest
@pytest.mark.skip(reason="not now")
def test_later():
    pass
""",
    "collection_error": """
import not_a_module
def test_x():
    pass
""",
    "mixed": """
import pytest
def test_pass():
    assert 1 == 1
def test_assert():
    assert [1, 2] == [1, 2, 3]
def test_raise_assertion():
    raise AssertionError("custom message")
def test_nameerror():
    undefined_name
def test_raises_ctx():
    with pytest.raises(ValueError):
        pass
def test_pytest_fail():
    pytest.fail("explicit failure")
@pytest.mark.skip(reason="nope")
def test_skip():
    pass
@pytest.fixture
def broken():
    raise RuntimeError("fixture broke")
def test_setup_error(broken):
    pass
""",
}


async def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, code in CASES.items():
        root = Path(tempfile.mkdtemp(prefix="junit-fixture-"))
        try:
            (root / "src").mkdir()
            (root / "deps").mkdir()
            for path, text in PR_FILES.items():
                (root / "src" / path).write_text(text)
            check, out = prepare_check_dirs(root, code.lstrip())
            raw = await run_test(root / "src", root / "deps", check, out)
            if raw.junit is None:
                raise SystemExit(f"{name}: no report (exit {raw.exit_code})\n{raw.output_tail}")
            (OUT / f"{name}.xml").write_bytes(raw.junit)
            print(f"{name}: exit {raw.exit_code}, {len(raw.junit)} bytes")
        finally:
            remove_tree(root)


if __name__ == "__main__":
    asyncio.run(main())
