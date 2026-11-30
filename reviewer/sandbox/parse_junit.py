"""Parse the JUnit XML report pytest writes, treating it as hostile input.

The PR's code runs in the same process as pytest, so it can write any report it
likes. The parser therefore:
- uses defusedxml, which refuses DTDs and entities (billion laughs, external entities);
- counts the <testcase> elements itself instead of trusting the totals pytest declares;
- truncates every piece of text, which later reaches the LLM and must be treated as data;
- raises InvalidReportError for anything malformed, so the caller reports "error".

Shape of a pytest report:

    <testsuites>
      <testsuite tests="2" failures="1" errors="0" skipped="0">
        <testcase classname="test_repro" name="test_ok"/>
        <testcase classname="test_repro" name="test_bug">
          <failure message="assert [1.5, 2.5] == [1.5, 2.5, 3.5]">...trace...
    test_repro.py:3: AssertionError</failure>
        </testcase>
      </testsuite>
    </testsuites>

A <failure> carries no exception type attribute. The type, and the file it was
raised in, are on the last line of the trace: "<file>:<line>: <ExceptionType>".
"""

import re
from dataclasses import dataclass
from xml.etree.ElementTree import Element

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import ParseError, fromstring

from reviewer.sandbox.data_models import Failure, SandboxError

MAX_TESTCASES = 1000
MAX_NAME_CHARS = 200
MAX_MESSAGE_CHARS = 500
MAX_TRACE_CHARS = 2000
MAX_FAILURES = 10  # failures kept in the result; the counts still include all of them

# Exceptions that mean "the test's own check did not hold": a plain assert,
# pytest.fail(), or pytest.raises() that saw no exception (pytest raises Failed).
VERDICT_EXCEPTIONS = frozenset({"AssertionError", "Failed"})

# Last line of a pytest trace: "test_repro.py:6: AssertionError".
_CRASH_LINE = re.compile(r"^(?P<file>\S+?):(?P<line>\d+): (?P<type>[\w.]+)$")


class InvalidReportError(SandboxError):
    """The JUnit report is malformed, unsafe to parse, or too large."""


@dataclass(frozen=True, slots=True)
class JUnitReport:
    """Counts and failures, computed from the <testcase> elements."""

    passed: int
    failed: int  # testcases with a <failure>
    errors: int  # testcases with an <error> (setup, teardown or collection problems)
    skipped: int
    failures: list[Failure]  # failed and errored testcases, truncated, at most MAX_FAILURES
    verdict_failures: int  # failed testcases whose own check failed inside the test file

    @property
    def total(self) -> int:
        return self.passed + self.failed + self.errors + self.skipped


def parse_junit(data: bytes, *, test_file: str = "test_repro.py") -> JUnitReport:
    """Parse a pytest JUnit XML report. Raises InvalidReportError.

    `test_file` is the bot's test file name. A failure only counts as a verdict
    (`verdict_failures`) when its exception is an assertion-type exception
    raised in that file. An AssertionError raised inside the PR's own code is a
    crash, not the test's check failing.
    """
    try:
        root = fromstring(data, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    except (ParseError, DefusedXmlException, ValueError) as err:
        raise InvalidReportError(f"cannot parse the JUnit report: {err}") from err

    if root.tag not in ("testsuites", "testsuite"):
        raise InvalidReportError(f"unexpected root element <{root.tag[:50]}>")

    passed = failed = errors = skipped = verdicts = 0
    failures: list[Failure] = []

    for count, case in enumerate(root.iter("testcase"), start=1):
        if count > MAX_TESTCASES:
            raise InvalidReportError(f"more than {MAX_TESTCASES} test cases")

        error = case.find("error")
        failure = case.find("failure")
        if error is not None:
            errors += 1
            outcome = error
        elif failure is not None:
            failed += 1
            outcome = failure
            if _is_verdict(failure, test_file):
                verdicts += 1
        elif case.find("skipped") is not None:
            skipped += 1
            continue
        else:
            passed += 1
            continue

        if len(failures) < MAX_FAILURES:
            failures.append(_to_failure(case, outcome))

    return JUnitReport(passed, failed, errors, skipped, failures, verdicts)


def _is_verdict(failure: Element, test_file: str) -> bool:
    """True if the failure's trace ends in an assertion-type exception raised in `test_file`."""
    lines = [line for line in (failure.text or "").splitlines() if line.strip()]
    if not lines:
        return False
    match = _CRASH_LINE.match(lines[-1].strip())
    if match is None:
        return False
    file_name = match["file"].rsplit("/", 1)[-1]
    exception = match["type"].rsplit(".", 1)[-1]  # "_pytest.outcomes.Failed" → "Failed"
    return file_name == test_file and exception in VERDICT_EXCEPTIONS


def _to_failure(case: Element, outcome: Element) -> Failure:
    classname = case.get("classname") or ""
    name = case.get("name") or "?"
    full_name = f"{classname}::{name}" if classname else name
    return Failure(
        name=_truncate(full_name, MAX_NAME_CHARS),
        message=_truncate(outcome.get("message") or "", MAX_MESSAGE_CHARS),
        trace=_truncate_tail(outcome.text or "", MAX_TRACE_CHARS),
    )


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _truncate_tail(text: str, limit: int) -> str:
    """Keep the end: the last lines of a trace hold the failing line and the exception."""
    return text if len(text) <= limit else "…" + text[-(limit - 1) :]
