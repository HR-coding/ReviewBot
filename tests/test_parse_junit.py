"""Parsing pytest's JUnit XML report (reviewer/sandbox/parse_junit.py).

The fixtures in tests/fixtures/junit/ are real reports from the sandbox
container (regenerate them with scripts/make_junit_fixtures.py). The hostile
reports are hand-written, because pytest would never produce them.
"""

from pathlib import Path

import pytest

from reviewer.sandbox.parse_junit import (
    MAX_MESSAGE_CHARS,
    MAX_TESTCASES,
    MAX_TRACE_CHARS,
    InvalidReportError,
    parse_junit,
)

JUNIT_DIR = Path(__file__).parent / "fixtures" / "junit"


def fixture(name: str) -> bytes:
    return (JUNIT_DIR / f"{name}.xml").read_bytes()


def case(body: str = "", name: str = "test_x") -> str:
    return f'<testcase classname="test_repro" name="{name}">{body}</testcase>'


def report(*cases: str) -> bytes:
    return f'<?xml version="1.0"?><testsuites><testsuite>{"".join(cases)}</testsuite></testsuites>'.encode()


class TestRealReports:
    def test_passed(self):
        r = parse_junit(fixture("passed"))
        assert (r.passed, r.failed, r.errors, r.skipped) == (1, 0, 0, 0)
        assert r.failures == []

    def test_assertion_failure_is_a_verdict(self):
        r = parse_junit(fixture("assertion_failed"))
        assert (r.failed, r.verdict_failures) == (1, 1)
        failure = r.failures[0]
        assert failure.name == "test_repro::test_includes_the_last_window"
        assert failure.message.startswith("assert [1.5, 2.5] == [1.5, 2.5, 3.5]")
        assert failure.trace.endswith("test_repro.py:3: AssertionError")

    def test_assert_inside_the_prs_code_is_not_a_verdict(self):
        r = parse_junit(fixture("assert_in_pr_code"))
        assert (r.failed, r.verdict_failures) == (1, 0)
        assert r.failures[0].trace.endswith("/work/stats.py:5: AssertionError")

    def test_all_skipped(self):
        r = parse_junit(fixture("all_skipped"))
        assert (r.passed, r.skipped, r.total) == (0, 1, 1)

    def test_collection_error(self):
        r = parse_junit(fixture("collection_error"))
        assert (r.errors, r.failed) == (1, 0)
        assert r.failures[0].message == "collection failure"
        assert "No module named 'not_a_module'" in r.failures[0].trace

    def test_mixed(self):
        r = parse_junit(fixture("mixed"))
        assert (r.passed, r.failed, r.errors, r.skipped) == (1, 5, 1, 1)
        # assert, raise AssertionError, pytest.raises (Failed), pytest.fail (Failed);
        # the NameError is the test crashing, not checking anything.
        assert r.verdict_failures == 4
        messages = {f.name.split("::")[1]: f.message for f in r.failures}
        assert messages["test_nameerror"].startswith("NameError")
        assert messages["test_setup_error"].startswith("failed on setup")


class TestCountsComeFromTheTestcases:
    def test_declared_totals_are_ignored(self):
        data = b'<testsuites><testsuite tests="99" failures="0" errors="0">' + case().encode() + b"</testsuite></testsuites>"
        r = parse_junit(data)
        assert r.total == 1 and r.passed == 1

    def test_bare_testsuite_root(self):
        r = parse_junit(b"<testsuite>" + case().encode() + b"</testsuite>")
        assert r.passed == 1

    def test_error_wins_over_failure_in_one_testcase(self):
        r = parse_junit(report(case('<failure message="a">x.py:1: AssertionError</failure><error message="b"/>')))
        assert (r.failed, r.errors) == (0, 1)

    def test_missing_attributes(self):
        r = parse_junit(report("<testcase><failure/></testcase>"))
        assert r.failed == 1 and r.verdict_failures == 0
        assert r.failures[0].name == "?" and r.failures[0].message == ""

    def test_verdict_needs_the_test_file(self):
        r = parse_junit(report(case("<failure>other_test.py:3: AssertionError</failure>")))
        assert r.verdict_failures == 0

    def test_qualified_failed_name(self):
        r = parse_junit(report(case("<failure>test_repro.py:3: _pytest.outcomes.Failed</failure>")))
        assert r.verdict_failures == 1


class TestHostileReports:
    @pytest.mark.parametrize(
        "data",
        [
            b"",
            b"not xml at all",
            b"<testsuites><testsuite>",  # truncated
            b"<html><body>hi</body></html>",  # wrong root
        ],
    )
    def test_malformed(self, data):
        with pytest.raises(InvalidReportError):
            parse_junit(data)

    def test_billion_laughs(self):
        data = b"""<?xml version="1.0"?>
<!DOCTYPE lolz [
  <!ENTITY lol "lol">
  <!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">
  <!ENTITY lol3 "&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;">
]>
<testsuites><testsuite><testcase name="&lol3;"/></testsuite></testsuites>"""
        with pytest.raises(InvalidReportError):
            parse_junit(data)

    def test_external_entity(self):
        data = b"""<?xml version="1.0"?>
<!DOCTYPE x [<!ENTITY secret SYSTEM "file:///etc/passwd">]>
<testsuites><testsuite><testcase name="t"><failure message="&secret;"/></testcase></testsuite></testsuites>"""
        with pytest.raises(InvalidReportError):
            parse_junit(data)

    def test_any_dtd_is_refused(self):
        with pytest.raises(InvalidReportError):
            parse_junit(b"<!DOCTYPE testsuites><testsuites/>")

    def test_too_many_testcases(self):
        with pytest.raises(InvalidReportError, match="more than"):
            parse_junit(report(*[case(name=f"t{i}") for i in range(MAX_TESTCASES + 1)]))

    def test_text_is_truncated(self):
        long_message = "m" * 10_000
        long_trace = "t" * 10_000 + "\ntest_repro.py:3: AssertionError"
        r = parse_junit(report(case(f'<failure message="{long_message}">{long_trace}</failure>', name="n" * 5000)))
        failure = r.failures[0]
        assert len(failure.message) == MAX_MESSAGE_CHARS
        assert len(failure.trace) == MAX_TRACE_CHARS
        assert failure.trace.endswith("test_repro.py:3: AssertionError")  # the end is kept
        assert len(failure.name) <= 200
        assert r.verdict_failures == 1  # decided on the full text, before truncation

    def test_failure_list_is_capped_but_counts_are_not(self):
        r = parse_junit(report(*[case("<failure>test_repro.py:1: AssertionError</failure>", name=f"t{i}") for i in range(50)]))
        assert r.failed == 50 and len(r.failures) == 10
