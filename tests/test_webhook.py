import pytest
import json
import logging
from pathlib import Path
from typing import Any
from collections.abc import Callable

from reviewer.agent import graph
from reviewer.agent.schemas import ReviewResult
from reviewer.github.client import Comparison
from reviewer.ingest import webhook
from reviewer.agent.nodes import ReviewError
from reviewer.agent.mcp_host import CheckRecord, PinnedArguments, ServerToolError
from reviewer.rag.models import RepoDoc
from reviewer.sandbox.data_models import CheckResult, Failure
from tests.conftest import a_finding

DIFFS_DIR = Path(__file__).parent / "fixtures" / "diffs"


def modified(body: bytes, change: Callable[[dict[str, Any]], None]) -> bytes:
    """Parse JSON bytes, mutate the dict via `change(data)`, and re-encode."""
    data = json.loads(body)
    change(data)
    return json.dumps(data).encode("utf-8")


def count_logs(caplog: pytest.LogCaptureFixture, text: str) -> int:
    """How many captured log lines contain `text` (with %s args filled in)."""
    return sum(text in record.getMessage() for record in caplog.records)


@pytest.fixture
def opened(load_fixture) -> bytes:
    """Raw bytes of the real `pull_request` / `opened` payload, the base for most variants."""
    return load_fixture("pull_request_opened")


class TestSecurity:
    """The signature is verified FIRST, before routing, parsing or queueing.

    Every request here lacks a valid signature, so every one must get a 401 and
    queue nothing:
    - missing header, a header made with the wrong secret (authenticity), and a
      body changed after signing (integrity);
    - an unsigned `ping`: 401, not 200, which proves verification happens before
      branching on the (unsigned) event header;
    - unsigned malformed JSON: 401, not 400, which proves verification happens
      before parsing, so unauthenticated input never reaches the parser.
    """

    def test_missing_signature_returns_401(self, post_webhook, opened, queued):
        resp = post_webhook("pull_request", opened, signed=False)

        assert resp.status_code == 401
        assert queued == []

    def test_wrong_secret_returns_401(self, post_webhook, opened, queued):
        resp = post_webhook("pull_request", opened, secret=b"wrong-secret")

        assert resp.status_code == 401
        assert queued == []

    def test_tampered_body_returns_401(self, post_webhook, sign, opened, queued):
        sig = sign(opened)
        tampered_body = opened + b" "  # single trailing space breaks HMAC

        resp = post_webhook("pull_request", tampered_body, signature=sig)

        assert resp.status_code == 401
        assert queued == []

    def test_unsigned_ping_returns_401(self, post_webhook, load_fixture, queued):
        # Signature check must happen BEFORE event routing: ping is the branch that
        # returns 200 early, so it's where an unverified answer would slip out.
        resp = post_webhook("ping", load_fixture("ping"), signed=False)

        assert resp.status_code == 401
        assert queued == []

    def test_unauthenticated_malformed_json_returns_401(self, post_webhook, queued):
        # Signature check must happen BEFORE JSON parsing (otherwise 400/422)
        resp = post_webhook("pull_request", b"{not-valid-json", signed=False)

        assert resp.status_code == 401
        assert queued == []

class TestEventRouting:
    """Signed requests are routed by the `X-GitHub-Event` header.

    - `ping` (sent when the webhook is created) → 200 `pong`; no work is queued.
    - Any event other than `pull_request` → 202 `ignored`; nothing is queued,
      even if its body looks like a PR event.
    """

    def test_ping_event_returns_200(self, post_webhook, load_fixture, queued):
        body = load_fixture("ping")

        resp = post_webhook("ping", body)

        assert resp.status_code == 200
        assert resp.json()["status"] == "pong"
        assert queued == []

    def test_unhandled_event_returns_202_ignored(self, post_webhook, opened, queued):
        resp = post_webhook("issues", opened)

        assert resp.status_code == 202
        assert resp.json()["status"] == "ignored"
        assert queued == []

class TestActionFilter:
    """Only `pull_request` actions that change the code get a review.

    - `opened`, `synchronize` (a new push) and `reopened` → 202 `queued`. The
      background task is called exactly once with (delivery_id, repo full_name,
      PR number, head sha), and the expected values are read from the payload,
      not hard-coded. For `synchronize`, the sha must be the NEW head commit.
    - `closed`, `labeled`, `edited`, `assigned`, ... → 202 `ignored`, nothing
      queued. Each queued task will mean a paid LLM call and a posted comment,
      so the filter runs in the endpoint, before `add_task`.

    Uses the `queued` fixture (a recorder in place of the real task).
    """

    def test_opened_queues_review(self, post_webhook, opened, queued):
        payload = json.loads(opened)
        expected_repo = payload["repository"]["full_name"]
        expected_number = payload["number"]
        expected_sha = payload["pull_request"]["head"]["sha"]
        delivery = "delivery"

        resp = post_webhook("pull_request", opened, delivery=delivery)

        assert resp.status_code == 202
        assert resp.json()["status"] == "queued"
        assert queued == [(delivery, expected_repo, expected_number, expected_sha)]

    def test_synchronize_queues_review_at_new_sha(self, post_webhook, load_fixture, opened, queued):
        # Real synchronize payload: a new push, so the head sha must be the NEW one.
        body = load_fixture("pull_request_synchronize")
        payload = json.loads(body)
        assert payload["pull_request"]["head"]["sha"] != json.loads(opened)["pull_request"]["head"]["sha"]
        delivery = "delivery-9"

        resp = post_webhook("pull_request", body, delivery=delivery)

        assert resp.status_code == 202
        assert resp.json()["status"] == "queued"
        assert queued == [
            (
                delivery,
                payload["repository"]["full_name"],
                payload["number"],
                payload["pull_request"]["head"]["sha"],
            )
        ]

    def test_reopened_queues_review(self, post_webhook, opened, queued):
        body = modified(opened, lambda d: d.update({"action": "reopened"}))
        payload = json.loads(body)
        delivery = "delivery-10"

        resp = post_webhook("pull_request", body, delivery=delivery)

        assert resp.status_code == 202
        assert resp.json()["status"] == "queued"
        assert queued == [
            (
                delivery,
                payload["repository"]["full_name"],
                payload["number"],
                payload["pull_request"]["head"]["sha"],
            )
        ]

    def test_closed_action_ignored(self, post_webhook, opened, queued):
        body = modified(opened, lambda d: d.update({"action": "closed"}))

        resp = post_webhook("pull_request", body)

        assert resp.status_code == 202
        assert resp.json()["status"] == "ignored"
        assert queued == []

    @pytest.mark.parametrize("action", ["labeled", "unlabeled", "assigned", "edited", "review_requested"])
    def test_other_actions_ignored(self, post_webhook, opened, queued, action):
        body = modified(opened, lambda d: d.update({"action": action}))

        resp = post_webhook("pull_request", body)

        assert resp.status_code == 202
        assert resp.json()["status"] == "ignored"
        assert queued == []

class TestValidation:
    """Signed `pull_request` events whose payload doesn't fit `PREvent` → 400, nothing queued.

    Covers malformed JSON, missing required fields (repository, number) and an
    empty head sha (`min_length=1`). The request is authentic, but the content
    is unusable, so the endpoint rejects it honestly instead of queueing a task
    that would crash later. Each case is a function that builds its bad body from
    the `opened` fixture, because parametrize values can't use fixtures directly.
    """

    @pytest.mark.parametrize(
        "make_body",
        [
            pytest.param(lambda _: b"{not-json", id="malformed-json"),
            pytest.param(lambda b: modified(b, lambda d: d.pop("repository", None)), id="missing-repository"),
            pytest.param(lambda b: modified(b, lambda d: d.pop("number", None)), id="missing-number"),
            pytest.param(lambda b: modified(b, lambda d: d["pull_request"]["head"].update({"sha": ""})),id="empty-sha"),
        ],
    )
    def test_invalid_payloads_return_400(
        self, post_webhook, opened, queued, make_body
    ):
        body = make_body(opened)

        resp = post_webhook("pull_request", body)

        assert resp.status_code == 400
        assert queued == []

class TestDeliveryHeader:
    """A signed `pull_request` without `X-GitHub-Delivery` → 400, nothing queued.

    The delivery ID is the dedupe key. With a default like "unknown", every such
    request would share one ID and all but the first would be dropped silently.
    """

    def test_missing_delivery_header_returns_400(self, client, sign, opened, queued):
        # Uses `client` directly: `post_webhook` always sets the header.
        headers = {"X-GitHub-Event": "pull_request", "X-Hub-Signature-256": sign(opened)}

        resp = client.post("/webhook/github", content=opened, headers=headers)

        assert resp.status_code == 400
        assert queued == []


class TestDeduplication:
    """The background task processes each `X-GitHub-Delivery` ID at most once.

    - Same delivery twice → reviewed and posted once, then "Duplicate delivery ignored".
    - Same payload under two different delivery IDs → reviewed twice (dedupe is
      per delivery, not per PR).
    - A delivery whose task FAILED is un-marked, so a redelivery is retried.

    Uses the REAL `process_pull_request` (not `queued`) with `fake_server` in
    place of the MCP connection and `fake_review` in place of the model's session,
    so no request reaches GitHub or Gemini. Dedupe happens after
    the response is sent, so the endpoint answers "queued" both times; only the
    logs and the fake's recorded reviews show the difference. The asserts count
    lines only the task produces (`"[id] Reviewing"`), because the endpoint's own
    "Queued" line also contains the delivery ID.
    """

    def test_duplicate_delivery_is_ignored(self, post_webhook, opened, caplog, fake_server, fake_review):
        caplog.set_level(logging.INFO, logger="reviewer.ingest.webhook")
        delivery = "delivery-17"

        first = post_webhook("pull_request", opened, delivery=delivery)
        second = post_webhook("pull_request", opened, delivery=delivery)

        # Dedupe runs in the background task, after the response is sent,
        # so the endpoint can only say "queued" both times.
        assert first.status_code == second.status_code == 202
        assert first.json()["status"] == second.json()["status"] == "queued"

        # Count the lines ONLY the task produces (the endpoint's "Queued" line also
        # contains the delivery ID, so "contains the ID" would prove nothing).
        assert count_logs(caplog, f"[{delivery}] Reviewing") == 1
        assert count_logs(caplog, f"[{delivery}] Duplicate delivery ignored") == 1
        # The side effect that matters: exactly one review on the PR.
        assert len(fake_server.reviews_posted) == 1

    def test_distinct_deliveries_both_process(self, post_webhook, opened, caplog, fake_server, fake_review):
        caplog.set_level(logging.INFO, logger="reviewer.ingest.webhook")
        delivery_1 = "delivery-dup-a"
        delivery_2 = "delivery-dup-b"  # a different delivery id, so it is not caught as a redelivery

        post_webhook("pull_request", opened, delivery=delivery_1)
        post_webhook("pull_request", opened, delivery=delivery_2)

        # Dedupe is per delivery ID, not per PR: same payload, two IDs → two reviews.
        assert count_logs(caplog, f"[{delivery_1}] Reviewing") == 1
        assert count_logs(caplog, f"[{delivery_2}] Reviewing") == 1
        assert count_logs(caplog, "Duplicate delivery ignored") == 0
        # One review: the second delivery is for a commit the PR's memory says was
        # already reviewed, so it posts nothing (redelivered events reach the PR once).
        assert len(fake_server.reviews_posted) == 1

    def test_failed_delivery_is_retried(self, post_webhook, opened, caplog, fake_server, fake_review):
        # GitHub's API fails (reported by the MCP server) → the task must un-mark the delivery ID, so when
        # GitHub (or you, via "Redeliver") sends the same delivery again, it runs again.
        caplog.set_level(logging.INFO, logger="reviewer.ingest.webhook")
        fake_server.error_to_raise = ServerToolError("get_pr_diff failed: GitHub API Error (500) : server error")
        delivery = "delivery-19"

        post_webhook("pull_request", opened, delivery=delivery)
        post_webhook("pull_request", opened, delivery=delivery)  # the redelivery

        # Both attempts got past the dedupe check: the ID was discarded after attempt 1.
        assert count_logs(caplog, f"[{delivery}] Reviewing") == 2
        assert count_logs(caplog, f"[{delivery}] Duplicate delivery ignored") == 0
        assert count_logs(caplog, f"[{delivery}] MCP server call failed: get_pr_diff failed") == 2
        assert fake_server.reviews_posted == []  # the diff fetch failed, so nothing posted
        assert delivery not in webhook.PROCESSED_DELIVERIES


class TestPostedReview:
    """What the task posts: one review per push, inline comments plus a summary written by host code.

    Uses `fake_server` + `fake_review`, so it's fully offline. The review's
    pieces are tested in test_render.py and test_validator.py; here, that the
    task wires them up on the right PR and commit.
    """

    def test_posts_a_review_with_inline_comments_on_the_head_commit(self, post_webhook, opened, fake_server, fake_review):
        payload = json.loads(opened)

        post_webhook("pull_request", opened, delivery="delivery-20")

        # The diff fetched from GitHub is exactly what the model reviewed.
        assert fake_review.diffs_reviewed == [fake_server.diff_to_return]
        (repo, number, head_sha, body, comments), = fake_server.reviews_posted
        assert (repo, number, head_sha) == (
            payload["repository"]["full_name"], payload["number"], payload["pull_request"]["head"]["sha"]
        )
        (comment,) = comments
        assert (comment["path"], comment["line"]) == ("calc.py", 2)
        assert "**FAKE FINDING**" in comment["body"]
        assert head_sha[:7] in body
        assert "**1 finding**: 🟠 1 (inline below)" in body

    def test_review_is_pinned_to_the_events_repo_pr_and_commit(self, post_webhook, opened, fake_server, fake_review):
        # The model's tools get these values from the signed event, never from the model.
        payload = json.loads(opened)

        post_webhook("pull_request", opened, delivery="delivery-27")

        assert fake_review.pinned == [
            PinnedArguments(
                repo=payload["repository"]["full_name"],
                pr_number=payload["number"],
                head_sha=payload["pull_request"]["head"]["sha"],
            )
        ]

    def test_no_findings_posts_a_review_saying_so(self, post_webhook, opened, fake_server, fake_review):
        fake_review.results_to_return = [ReviewResult(findings=[])]

        post_webhook("pull_request", opened, delivery="delivery-35")

        ((*_, body, comments),) = fake_server.reviews_posted
        assert comments == [] and "✅ No new issues found." in body

    def test_a_finding_outside_the_diff_goes_in_the_summary(self, post_webhook, opened, fake_server, fake_review):
        fake_review.results_to_return = [ReviewResult(findings=[a_finding(line=40, title="Far away")])]

        post_webhook("pull_request", opened, delivery="delivery-36")

        ((*_, body, comments),) = fake_server.reviews_posted
        assert comments == []
        assert "`calc.py:40` **Far away**" in body
        assert fake_review.corrections == []  # not something the model is asked to fix

    def test_repo_docs_for_the_reviewed_files_go_to_the_review(self, post_webhook, opened, fake_server, fake_review):
        payload = json.loads(opened)
        doc = RepoDoc(path="docs/a.md", heading_path="docs/a.md > A", start_line=1, end_line=3, text="## A", score=0.7)
        fake_server.docs_to_return = [doc]

        post_webhook("pull_request", opened, delivery="delivery-31")

        # Asked for candidates for the same diff the model reviews, for the event's repo.
        assert fake_server.docs_requested == [(payload["repository"]["full_name"], fake_server.diff_to_return)]
        assert fake_server.docs_limits == [20]
        assert fake_review.docs_offered == [[doc]]
        assert fake_review.docs == [[doc]]
        assert "docs/a.md" not in fake_server.bodies[0]  # the review never lists the docs

    def test_only_the_docs_the_model_picks_go_to_the_review(self, post_webhook, opened, fake_server, fake_review):
        docs = [
            RepoDoc(path=f"docs/{n}.md", heading_path=f"docs/{n}.md > {n}", start_line=1, end_line=3, text="## x", score=0.03)
            for n in ("a", "b", "c")
        ]
        fake_server.docs_to_return = docs
        fake_review.docs_to_pick = {"docs/b.md"}

        post_webhook("pull_request", opened, delivery="delivery-34")

        assert fake_review.docs == [[docs[1]]]

    def test_no_docs_are_looked_up_when_nothing_is_reviewed(self, post_webhook, opened, fake_server, fake_review):
        fake_server.diff_to_return = (DIFFS_DIR / "06_binary.diff").read_bytes().decode("utf-8")

        post_webhook("pull_request", opened, delivery="delivery-32")

        assert fake_server.docs_requested == []

    def test_no_docs_are_looked_up_for_a_diff_too_big_to_review(
        self, post_webhook, opened, fake_server, fake_review, monkeypatch
    ):
        monkeypatch.setattr(graph, "MAX_DIFF_CHARS", 10)

        post_webhook("pull_request", opened, delivery="delivery-33")

        assert fake_server.docs_requested == []
        assert fake_review.docs == [[]]

    def test_checks_that_ran_are_listed_in_the_summary(self, post_webhook, opened, fake_server, fake_review):
        failed = CheckResult(
            status="failed", passed=0, failed=1, errors=0, skipped=0, duration_s=0.4, output_tail="",
            failures=[Failure(name="test_repro::test_last_window", message="assert [1.5] == [1.5, 2.5]", trace="")],
        )
        fake_review.checks_to_return = [CheckRecord("def test_last_window(): ...", failed)]

        post_webhook("pull_request", opened, delivery="delivery-28")

        body = fake_server.bodies[0]
        assert "**Checks run in the sandbox (1 check):**" in body
        assert "- 🔴 bug confirmed (1 test failed)\n  - `test_repro::test_last_window`: `assert [1.5] == [1.5, 2.5]`" in body

    def test_no_checks_means_no_checks_section(self, post_webhook, opened, fake_server, fake_review):
        post_webhook("pull_request", opened, delivery="delivery-29")

        assert "Checks run" not in fake_server.bodies[0]

    @pytest.mark.parametrize("check_failed", [True, False])
    def test_verified_is_shown_only_if_the_findings_check_failed(
        self, post_webhook, opened, fake_server, fake_review, check_failed
    ):
        result = CheckResult(
            status="failed" if check_failed else "passed", passed=int(not check_failed), failed=int(check_failed),
            errors=0, skipped=0, duration_s=0.1, output_tail="", failures=[],
        )
        fake_review.checks_to_return = [CheckRecord("def test_x(): ...", result, finding="FAKE FINDING")]
        # The model's own flag is not trusted either way: only the check decides.
        fake_review.results_to_return = [ReviewResult(findings=[a_finding(verified_by_check=not check_failed)])]

        post_webhook("pull_request", opened, delivery="delivery-37")

        ((*_, comments),) = fake_server.reviews_posted
        assert ("confirmed by a failing test" in comments[0]["body"]) is check_failed

    def test_summary_header_shows_the_parsed_size(self, post_webhook, opened, fake_server, fake_review):
        # The default fake diff is 16_multi_file (3 files, +3 / -2, matching git --numstat).
        post_webhook("pull_request", opened, delivery="delivery-22")

        assert "_3 files changed, +3 / −2_" in fake_server.bodies[0]

    def test_unparseable_diff_posts_an_error_and_is_not_retried(self, post_webhook, opened, caplog, fake_server, fake_review):
        # A malformed diff never reaches the LLM. The PR gets an explicit
        # review, and the delivery stays claimed because a retry would fail the same way.
        caplog.set_level(logging.INFO)
        fake_server.diff_to_return = "diff --git a/a.py b/a.py\n@@ -1,2 +1,2 @@\n-only one line\n"
        delivery = "delivery-23"

        post_webhook("pull_request", opened, delivery=delivery)
        post_webhook("pull_request", opened, delivery=delivery)  # the redelivery

        assert fake_review.diffs_reviewed == []
        (body,) = fake_server.bodies
        assert "Not reviewed: the diff could not be parsed" in body
        assert count_logs(caplog, "Could not parse the diff") == 1
        assert count_logs(caplog, f"[{delivery}] Duplicate delivery ignored") == 1
        assert delivery in webhook.PROCESSED_DELIVERIES

    def test_no_text_changes_skips_the_llm(self, post_webhook, opened, fake_server, fake_review):
        # A pure rename has no hunks, so there is nothing to send to Gemini.
        fake_server.diff_to_return = (
            "diff --git a/old.txt b/new.txt\n"
            "similarity index 100%\n"
            "rename from old.txt\n"
            "rename to new.txt\n"
        )

        post_webhook("pull_request", opened, delivery="delivery-24")

        assert fake_review.diffs_reviewed == []
        (body,) = fake_server.bodies
        assert "Nothing to review: this push has no reviewable text changes" in body
        assert "_1 file changed, +0 / −0_" in body
        assert "Not reviewed" not in body  # a rename is kept, just has no lines

    def test_skipped_files_are_listed_and_never_sent_to_the_llm(self, post_webhook, opened, fake_server, fake_review):
        # A lockfile next to real code. Only the code reaches Gemini; the
        # lockfile is named in the summary, so nothing is skipped silently.
        code = fake_server.diff_to_return  # 16_multi_file: 3 reviewable files
        lockfile = (
            "diff --git a/uv.lock b/uv.lock\n"
            "index 1111111..2222222 100644\n"
            "--- a/uv.lock\n"
            "+++ b/uv.lock\n"
            "@@ -1 +1 @@\n"
            "-version = 1\n"
            "+version = 2\n"
        )
        fake_server.diff_to_return = code + lockfile

        post_webhook("pull_request", opened, delivery="delivery-25")

        assert fake_review.diffs_reviewed == [code]
        body = fake_server.bodies[0]
        assert "_4 files changed, +4 / −3_" in body  # the header still counts the whole push
        assert "**Not reviewed (1 file):**\n- `uv.lock` (lockfile)" in body

    def test_only_skipped_files_skips_the_llm(self, post_webhook, opened, fake_server, fake_review):
        fake_server.diff_to_return = (DIFFS_DIR / "06_binary.diff").read_bytes().decode("utf-8")

        post_webhook("pull_request", opened, delivery="delivery-26")

        assert fake_review.diffs_reviewed == []
        (body,) = fake_server.bodies
        assert "Nothing to review" in body
        assert "- `img.png` (binary)" in body

    def test_failed_review_posts_nothing_and_is_retried(self, post_webhook, opened, caplog, fake_server, fake_review):
        # E.g. Gemini's free tier returns 429 → no review, and Redeliver retries.
        caplog.set_level(logging.INFO, logger="reviewer.ingest.webhook")
        fake_review.error_to_raise = ReviewError("rate limited", status_code=429)
        delivery = "delivery-21"

        post_webhook("pull_request", opened, delivery=delivery)
        post_webhook("pull_request", opened, delivery=delivery)  # the redelivery

        assert count_logs(caplog, f"[{delivery}] Reviewing") == 2
        assert count_logs(caplog, f"[{delivery}] Duplicate delivery ignored") == 0
        assert count_logs(caplog, "status=429") == 2
        assert fake_server.reviews_posted == []
        assert delivery not in webhook.PROCESSED_DELIVERIES


class TestCorrections:
    """Findings the validator rejects go back to the same model conversation, at most twice."""

    def test_a_rejected_finding_is_sent_back_and_the_correction_posted(self, post_webhook, opened, fake_server, fake_review):
        fake_review.results_to_return = [
            ReviewResult(findings=[a_finding(path="nowhere.py")]),
            ReviewResult(findings=[a_finding(title="Moved")]),
        ]

        post_webhook("pull_request", opened, delivery="delivery-40")

        assert fake_review.corrections == [["finding 1 ('FAKE FINDING'): 'nowhere.py' is not a file in this diff"]]
        ((*_, comments),) = fake_server.reviews_posted
        assert ["**Moved**" in c["body"] for c in comments] == [True]

    def test_after_two_corrections_what_still_fails_is_dropped(self, post_webhook, opened, fake_server, fake_review):
        fake_review.results_to_return = [
            ReviewResult(findings=[a_finding(path="nowhere.py"), a_finding(title="Good")])
        ]

        post_webhook("pull_request", opened, delivery="delivery-41")

        assert len(fake_review.corrections) == 2
        ((*_, body, comments),) = fake_server.reviews_posted
        assert ["**Good**" in c["body"] for c in comments] == [True]
        assert "nowhere.py" not in body


def pushed(body: bytes, sha: str) -> bytes:
    """The same PR's event after a push: head at `sha`."""
    return modified(body, lambda d: d["pull_request"]["head"].update(sha=sha))


SECOND = "b" * 40


class TestMemory:
    """Per PR, the reviewed commit and the open findings are kept for the next push."""

    def test_the_next_push_reviews_only_the_new_commits(self, post_webhook, opened, fake_server, fake_review):
        first_sha = json.loads(opened)["pull_request"]["head"]["sha"]
        post_webhook("pull_request", opened, delivery="delivery-50")
        new_code = "diff --git a/new.py b/new.py\n--- a/new.py\n+++ b/new.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n"
        fake_server.compare_to_return = Comparison("ahead", False, new_code)
        fake_review.results_to_return = [ReviewResult(findings=[])]

        post_webhook("pull_request", pushed(opened, SECOND), delivery="delivery-51")

        assert fake_server.compared == [(first_sha, SECOND)]
        assert fake_review.diffs_reviewed[1] == new_code
        assert fake_server.pr_diffs_fetched == 1  # only for the first review
        body = fake_server.bodies[1]
        assert f"commits since {first_sha[:7]}" in body

    def test_open_findings_go_to_the_next_review_and_a_fixed_one_gets_a_reply(
        self, post_webhook, opened, fake_server, fake_review
    ):
        post_webhook("pull_request", opened, delivery="delivery-52")
        fake_server.compare_to_return = Comparison("ahead", False, fake_server.diff_to_return)
        fake_review.results_to_return = [ReviewResult(findings=[], fixed_previous=[1])]

        post_webhook("pull_request", pushed(opened, SECOND), delivery="delivery-53")

        (previous,) = fake_review.previous[1]
        assert (previous.id, previous.path, previous.line, previous.title) == (1, "calc.py", 2, "FAKE FINDING")
        assert previous.comment_id == 1000  # the id GitHub gave the first review's comment
        repo, number, comment_id, reply = fake_server.replies[0]
        assert (comment_id, reply) == (1000, f"✅ Fixed in {SECOND[:7]}.")
        assert "**Fixed since the last review:**\n- #1 `calc.py:2` FAKE FINDING" in fake_server.bodies[1]

    def test_an_unfixed_finding_stays_open_and_is_not_reported_again(self, post_webhook, opened, fake_server, fake_review):
        post_webhook("pull_request", opened, delivery="delivery-54")
        fake_server.compare_to_return = Comparison("ahead", False, fake_server.diff_to_return)
        # The model repeats it, is told not to, then leaves it out.
        fake_review.results_to_return = [ReviewResult(findings=[a_finding()]), ReviewResult(findings=[])]

        post_webhook("pull_request", pushed(opened, SECOND), delivery="delivery-55")
        post_webhook("pull_request", pushed(opened, "c" * 40), delivery="delivery-56")

        assert fake_review.corrections[0] == ["finding 1 ('FAKE FINDING') repeats earlier finding id 1: don't report it again"]
        assert fake_server.replies == []
        assert "**Still open from earlier reviews:**\n- #1 `calc.py:2` FAKE FINDING" in fake_server.bodies[1]
        assert [p.id for p in fake_review.previous[2]] == [1]  # still open a push later

    def test_new_findings_get_new_ids(self, post_webhook, opened, fake_server, fake_review):
        post_webhook("pull_request", opened, delivery="delivery-57")
        fake_server.compare_to_return = Comparison("ahead", False, fake_server.diff_to_return)
        fake_review.results_to_return = [ReviewResult(findings=[a_finding(line=3, title="Second")])]
        post_webhook("pull_request", pushed(opened, SECOND), delivery="delivery-58")
        fake_review.results_to_return = [ReviewResult(findings=[])]

        post_webhook("pull_request", pushed(opened, "c" * 40), delivery="delivery-59")

        assert [(p.id, p.title, p.comment_id) for p in fake_review.previous[2]] == [
            (1, "FAKE FINDING", 1000), (2, "Second", 2000)
        ]

    @pytest.mark.parametrize(
        "compare",
        [
            Comparison("diverged", False, "x"),  # a force-push
            ServerToolError("get_compare_diff failed: 404"),  # the last reviewed commit is gone
            Comparison("ahead", True, "main's changes too"),  # main merged into the branch
        ],
    )
    def test_the_whole_pr_is_reviewed_when_the_new_commits_cant_be(self, post_webhook, opened, fake_server, fake_review, compare):
        post_webhook("pull_request", opened, delivery="delivery-60")
        fake_server.compare_to_return = compare

        post_webhook("pull_request", pushed(opened, SECOND), delivery="delivery-61")

        assert fake_server.pr_diffs_fetched == 2
        assert fake_review.diffs_reviewed[1] == fake_server.diff_to_return
        assert "commits since" not in fake_server.bodies[1]

    def test_a_failed_review_changes_no_memory(self, post_webhook, opened, fake_server, fake_review):
        first_sha = json.loads(opened)["pull_request"]["head"]["sha"]
        post_webhook("pull_request", opened, delivery="delivery-62")
        fake_server.compare_to_return = Comparison("ahead", False, fake_server.diff_to_return)
        fake_review.error_to_raise = ReviewError("rate limited", status_code=429)
        post_webhook("pull_request", pushed(opened, SECOND), delivery="delivery-63")
        fake_review.error_to_raise = None

        post_webhook("pull_request", pushed(opened, SECOND), delivery="delivery-63")  # the redelivery

        assert fake_server.compared == [(first_sha, SECOND)] * 2  # still from the last REVIEWED commit
        assert len(fake_server.reviews_posted) == 2
        assert [p.id for p in fake_review.previous[-1]] == [1]

    def test_other_prs_have_their_own_memory(self, post_webhook, opened, fake_server, fake_review):
        post_webhook("pull_request", opened, delivery="delivery-64")

        other = modified(opened, lambda d: d.update(number=d["number"] + 1))
        post_webhook("pull_request", other, delivery="delivery-65")

        assert fake_server.compared == []
        assert fake_review.previous[1] == []
