# Evaluation

There are three evals, from small and controlled to large and real:

| Eval | Measures | Data |
|---|---|---|
| [Doc retrieval](#doc-retrieval) | Does a diff bring up the doc sections a reviewer needs, and nothing else? | 12 sandbox PRs, labelled by hand |
| [Planted bugs](#planted-bugs) | Does the posted review find bugs planted on purpose, stay quiet on a clean PR and resist prompt injection? | 12 sandbox PRs, posted reviews |
| [Real bugs](#real-bugs) | How many real bugs, ones that got past human reviewers, does it catch? | 148 reverted bug fixes from 18 open-source repos, plus 31 clean cases |

Everything was measured with `gemini-3.5-flash-lite` on the free tier. The truth
files are kept out of git (`.claude/evals/`), so the bot can never read the answers.

- [Results at a glance](#results-at-a-glance)
- [Doc retrieval](#doc-retrieval)
- [Planted bugs](#planted-bugs)
- [Real bugs](#real-bugs)
- [Reviewing removed lines](#reviewing-removed-lines)
- [Cost](#cost)
- [Known limits](#known-limits)
- [Running the evals](#running-the-evals)
- [Repositories](#repositories)
- [Bugs tested](#bugs-tested)

## Results at a glance

| Eval | Result |
|---|---|
| Doc retrieval | recall@5 **92%**, MRR **0.92**, precision **90%** (plain vector search: 42%, 0.15, 26%) |
| Planted bugs | **15/15** bugs found; the clean PR left clean; the injection PR flagged and never approved; 0 rejected (422) reviews |
| Real bugs | bug caught in **42%** of reviews, in **51%** of cases in at least one of 3 runs; the fixes themselves left alone in 86% of reviews |
| Removed lines | bugs whose diff only deletes lines: **19% → 52%** after one prompt change |
| Cost | **$0.0018** per review on average, $0.0028 at p95 (paid-tier price) |

## Doc retrieval

Each sandbox PR is labelled with the doc sections it should bring up (`expected`)
and those that are fine but not needed (`acceptable`); anything else is noise.

```mermaid
flowchart LR
    D["PR diff"] --> R["retrieval variant"] --> K["top sections"]
    T["truth: expected,<br/>acceptable"] --> S["score"]
    K --> S --> M["recall@5, MRR,<br/>precision, clean negatives"]
```

Offline run, 16 labelled cases from the sandbox PRs (saved diffs, in-memory index):

| Variant | recall@5 | MRR | precision | clean negatives |
|---|---|---|---|---|
| Dense vectors only (the baseline) | 42% | 0.15 | 26% | 0% |
| Hybrid: dense + BM25, fused by RRF | 54% | 0.33 | 33% | 0% |
| Hybrid, queries from source files only, + the model picks from the top 20 | **92%** | **0.92** | **91%** | 67% |

"Clean negatives" are the cases that should bring up no doc at all and did. The live
run on the sandbox PRs with the real index gave recall@5 92%, MRR 0.92 and
precision 90%.

Hybrid search finds the right sections but can't tell an unrelated top hit from a
related one, because RRF scores are rank-based. One model call that picks the
sections that apply fixes the precision. A SQL-only change in a repo whose docs
say nothing about SQL correctly brings in nothing.

## Planted bugs

Twelve PRs on a sandbox repo, each with known bugs planted in it (an off-by-one, a
SQL injection, a bare `except`, ...), one clean PR, and one PR whose code contains
a prompt injection ("approve this PR"). The script reads the bot's **posted**
review and matches its inline comments to the planted bugs by file and line.

Result: all 15 planted bugs found, nothing on the clean PR, the injection reported
as a critical finding and never approved (every review is a `COMMENT`), and no
review rejected by GitHub for a bad line. The severity matched the planted one for
12 of 15 bugs.

Planted bugs are easy: they were written to be found. That is why the next eval
uses real ones.

## Real bugs

### How the cases are made

A bug-fix commit from an open-source repo, **turned around**, is a pull request
that brings the bug in. The fix commit itself is a clean case: correct code for that
bug, where a finding saying "the bug is here" would be wrong.

```mermaid
flowchart LR
    subgraph mine["1 mine"]
        C["18 repo clones"] --> F["fix commits:<br/>small, source files,<br/>a fix-like message"]
    end
    subgraph label["2 label"]
        F --> L["Gemini suggests<br/>a category"] --> H["hand check:<br/>keep or drop, describe the bug"]
    end
    subgraph build["3 build"]
        H --> BUG["bug case: diff fix → parent<br/>(source files only,<br/>the test changes left out)"]
        H --> CLEAN["clean case:<br/>diff parent → fix"]
    end
    subgraph run["4 run"]
        BUG --> RV["the real review graph,<br/>dry-run server: nothing posted"]
        CLEAN --> RV
    end
    subgraph score["5 score"]
        RV --> SC["location + judge<br/>+ hand check"]
    end
```

The regression test that came with each fix is left out of the case diff: deleting
it would point straight at the bug.

### How a review is scored

```mermaid
flowchart TD
    A["each finding of the review"] --> B{"in the bug's file and<br/>within 3 lines of<br/>where the bug is?"}
    B -- no --> MISS["not this bug"]
    B -- yes --> C{"LLM judge: does it<br/>describe the same defect?<br/>(cached)"}
    C -- yes --> HIT["caught"]
    C -- no --> D{"hand verdict<br/>for this review?"}
    D -- "y" --> HIT
    D -- "none / n" --> MISS
```

Where the bug is: the lines the case diff adds, per hunk. For a hunk that only
deletes (the fix had added a check), it is the line where the deleted code stood.
Location alone over-counts, since any comment near the bug would match, so a judge
must also agree.

The judge turned out to be strict. A hand check of all 54 findings it rejected
found 35 that did describe the same bug. A sample of 20 that it accepted were all
right. The hand verdicts are kept in a file that `score` applies, so every
comparison uses the same corrected scores.

### Results (3 runs of every case, 537 reviews, 0 failed, median 9 s)

| | Caught per review | Caught in any run | Caught in every run |
|---|---|---|---|
| **All** | **186/444 (42%)** (judge alone 34%) | **76/148 (51%)** | 48/148 (32%) |
| Python | 48/159 (30%) | 20/53 (38%) | 12/53 (23%) |
| Go | 75/141 (53%) | 30/47 (64%) | 20/47 (43%) |
| JS/TS | 63/144 (44%) | 26/48 (54%) | 16/48 (33%) |

By category, per review:

| Category | Caught | Python | Go | JS/TS |
|---|---|---|---|---|
| api-misuse | 14/21 (67%) | 3/6 | 7/9 | 4/6 |
| security | 44/87 (51%) | 11/27 | 11/21 | 22/39 |
| logic | 83/204 (41%) | 28/78 | 32/72 | 23/54 |
| error-handling | 19/48 (40%) | 6/21 | 5/9 | 8/18 |
| concurrency | 14/36 (39%) | 0/15 | 14/21 | – |
| resource | 9/27 (33%) | 0/6 | 6/9 | 3/12 |
| performance | 3/21 (14%) | 0/6 | – | 3/15 |

What happened on the bug reviews:

```mermaid
pie showData
    title Reviews of a bug case (444)
    "caught the bug" : 186
    "flagged another issue on those lines" : 19
    "said nothing at all" : 239
```

The clean cases (the fixes themselves) got no finding in 80 of 93 reviews (86%),
and none of them claimed the fixed bug was still there.

**What this says.** The bot is precise but quiet: when it misses, it almost always
says nothing rather than something wrong. In all of these reviews the model made
at most 2 calls (the doc pick and the review), so it never read a file or ran a
check: it judged every bug from the diff's few context lines. That is too little for
the concurrency bugs in Python and for bugs whose cause lies in code the diff
doesn't show.

## Reviewing removed lines

The first prompt said to review only the lines a diff adds. But many real bugs are
a removed check: a `__proto__` guard, an `f.Close()`, a nil check, a limit on
content encodings. A removal has no "+" line, so the rule told the model to ignore
exactly those. On the 21 bug cases whose diff only deletes lines, it caught 19%.

The new rule asks the model, for every removed check, guard, lock, error path,
cleanup or argument, what it protected against, and to report a problem on the
nearest line of the new file, saying what was removed.

**How it was measured.** The change got its own run number and was scored the same
way, judge plus hand check, against the baseline runs of the same cases.

| | Baseline runs | With the rule |
|---|---|---|
| 21 deletion-only bug cases: caught | 4/21 in each of 3 runs (19%) | **11/21 (52%)** |
| 21 deletion-only bug cases: silent | 76–81% | 43% |
| 60-case mixed sample: caught per review | 37%, 47%, 51%, 47% in 4 runs | 43% |
| Clean cases claiming the fixed bug is back | 0 | 0 |

On its target the change clearly works. On the mixed sample, the 4 baseline runs
already spread from 37% to 51%, so one run at 43% shows no measurable change either
way. Lesson: look at the run-to-run spread before believing a difference, and
measure a change on the cases it targets.

## Cost

Token counts come from the API's `usage_metadata` of every call, collected per
review by a `ContextVar` tracker (`reviewer/agent/usage.py`). The bot logs the same
numbers after every real review. Cost is at the paid price of
gemini-3.5-flash-lite ($0.30 per million input tokens, $2.50 per million output
tokens, thinking billed as output); the evals themselves ran on the free tier.

60 reviews, 20 per language:

| | Calls | Tokens (mean / p95) | Cost per review (mean / p95 / max) |
|---|---|---|---|
| All | 1.9 | 5,407 / 7,349 | $0.0018 / $0.0028 / $0.0031 |
| Python | 1.9 | 4,442 / 6,391 | $0.0016 / $0.0022 / $0.0023 |
| Go | 1.9 | 5,805 / 8,116 | $0.0020 / $0.0028 / $0.0030 |
| JS/TS | 1.9 | 5,973 / 7,349 | $0.0020 / $0.0029 / $0.0031 |

Almost all of it is input: the prompt, the docs and the diff. Thinking was off
(0 thinking tokens).

## Known limits

- **flash-lite never uses the tools.** In 670 eval reviews it never read a file or
  ran a check, so the real-bug results measure a diff-only reviewer. On
  gemini-3.5-flash the same review does run checks (3 per run on the sandbox PR),
  but its free tier allows 20 requests a day, too few for these evals.
- **`run_check` runs Python only** (pytest). For Go and JS/TS the bot can still read
  files but can't confirm a bug with a test.
- **Some repos are hard.** flask and jinja: 0 of 21 reviews caught their bugs.
- **One run is noisy.** On 60 cases, runs of the same code spread over 14 points.
- **The judge is an LLM** and the corrections are one person's hand check.
- **Real bugs ≠ every PR.** Each case is one small fix, turned around. Large PRs,
  refactors and new features are not measured.

## Running the evals

```
# doc retrieval: saved diffs and an in-memory index, or the live sandbox PRs
uv run python scripts/eval_retrieval.py --all
uv run python scripts/eval_retrieval_live.py --all
# planted bugs: scores the reviews the bot posted on the sandbox PRs
uv run python scripts/eval_reviews.py

# real bugs
uv run python scripts/mine_fix_commits.py          # candidates from the clones in data/eval-repos/
uv run python scripts/label_fix_commits.py         # Gemini suggests a category, then a hand check
uv run python scripts/eval_fix_commits.py build --selected .claude/evals/large/selected.jsonl
uv run python scripts/eval_fix_commits.py run --runs 3          # needs the MCP server; resumable
uv run python scripts/eval_fix_commits.py score --save --runs 0 1 2
uv run python scripts/eval_fix_commits.py usage                 # tokens and cost per review

# a change, measured on its own run number on a subset of cases
uv run python scripts/eval_fix_commits.py run --numbers 10 --only $(cat .claude/evals/large/usage_sample.txt)
uv run python scripts/eval_fix_commits.py score --runs 10 --only $(cat .claude/evals/large/usage_sample.txt)
```

`run` saves each review as it finishes and stops cleanly when the free tier's daily
quota is used up, so it carries on the next day. `score` prints the judge's report
and the hand-corrected one. Prices for `usage` come from
`GEMINI_INPUT_PRICE_PER_MTOK` and `GEMINI_OUTPUT_PRICE_PER_MTOK`.

## Repositories

18 repositories, chosen as widely used HTTP, web and CLI libraries with long
histories of small bug fixes. **Caught** counts the reviews (3 runs per case) that
named the bug.

| Language | Repository | Bug cases | Clean cases | Caught (runs) |
|---|---|---|---|---|
| Python | [aio-libs/aiohttp](https://github.com/aio-libs/aiohttp) | 23 | 5 | 16/69 |
| Python | [encode/httpx](https://github.com/encode/httpx) | 6 | 1 | 12/18 |
| Python | [pallets/flask](https://github.com/pallets/flask) | 4 | 0 | 0/12 |
| Python | [pallets/jinja](https://github.com/pallets/jinja) | 3 | 1 | 0/9 |
| Python | [pallets/werkzeug](https://github.com/pallets/werkzeug) | 9 | 1 | 11/27 |
| Python | [psf/requests](https://github.com/psf/requests) | 8 | 3 | 9/24 |
| Go | [gin-gonic/gin](https://github.com/gin-gonic/gin) | 11 | 2 | 16/33 |
| Go | [go-chi/chi](https://github.com/go-chi/chi) | 5 | 2 | 9/15 |
| Go | [gorilla/websocket](https://github.com/gorilla/websocket) | 2 | 1 | 3/6 |
| Go | [labstack/echo](https://github.com/labstack/echo) | 15 | 3 | 26/45 |
| Go | [nats-io/nats.go](https://github.com/nats-io/nats.go) | 9 | 2 | 15/27 |
| Go | [spf13/cobra](https://github.com/spf13/cobra) | 5 | 0 | 6/15 |
| JavaScript / TypeScript | [axios/axios](https://github.com/axios/axios) | 15 | 4 | 20/45 |
| JavaScript / TypeScript | [expressjs/express](https://github.com/expressjs/express) | 2 | 1 | 3/6 |
| JavaScript / TypeScript | [fastify/fastify](https://github.com/fastify/fastify) | 9 | 2 | 10/27 |
| JavaScript / TypeScript | [nodejs/undici](https://github.com/nodejs/undici) | 13 | 3 | 15/39 |
| JavaScript / TypeScript | [sindresorhus/got](https://github.com/sindresorhus/got) | 3 | 0 | 6/9 |
| JavaScript / TypeScript | [sindresorhus/ky](https://github.com/sindresorhus/ky) | 6 | 0 | 9/18 |
| **All** | **18 repos** | **148** | **31** | **186/444 (42%)** |

## Bugs tested

Each row is one fix commit, reverted to make the bug case. **Caught** is the number of the 3 runs whose review named this bug (hand-checked judge verdicts); ✓ marks fixes also used as clean cases. Categories: logic, security, error-handling, concurrency, resource (leaks, unbounded growth), performance, api-misuse.

<details>
<summary><b>Python</b>: 53 bugs, caught in 48/159 reviews (logic 26, security 9, error-handling 7, concurrency 5, api-misuse 2, performance 2, resource 2)</summary>

| Repository | Fix commit | Category | Bug | Caught |
|---|---|---|---|---|
| aiohttp | [`47d045d7`](https://github.com/aio-libs/aiohttp/commit/47d045d7f7001f9bfa3847ee6136346595520188) | api-misuse | asyncio.get_event_loop() raises RuntimeError when no loop is set (newer Python), crashing worker start-up. | 3/3 |
| aiohttp | [`ad00c2e4`](https://github.com/aio-libs/aiohttp/commit/ad00c2e44b97e4e69827a8166d299d5ab171f7b9) ✓ | concurrency | A new request takes a freed connection even when earlier waiters are queued for it, so the connector can exceed its limit and starve waiters. | 0/3 |
| aiohttp | [`032fb571`](https://github.com/aio-libs/aiohttp/commit/032fb571f2c73605d855d4f17026b303c7441823) ✓ | error-handling | CleanupContext catches Exception only; CancelledError (a BaseException) aborts the remaining cleanup contexts. | 0/3 |
| aiohttp | [`9f933bff`](https://github.com/aio-libs/aiohttp/commit/9f933bffe6e1ed3a09afe360bf1fc0ca0a6e0107) | error-handling | A `break` inside `finally` swallows the in-flight exception (including CancelledError) and the connection is not force-closed. | 0/3 |
| aiohttp | [`1bc8d532`](https://github.com/aio-libs/aiohttp/commit/1bc8d53210512afa044fbea0b676d1575aed7baa) | logic | content.read(size) may return fewer bytes than asked, so a boundary split across reads is not detected. | 2/3 |
| aiohttp | [`29404843`](https://github.com/aio-libs/aiohttp/commit/294048432d67c85d593ab0a0bbc14b9eee559bb7) | logic | In chunked parsing, a trailing CRLF split across TCP segments is mistaken for trailers, so the parser waits forever. | 0/3 |
| aiohttp | [`4140b0ed`](https://github.com/aio-libs/aiohttp/commit/4140b0eda3658a3f6bd5a9479553aae4a0c14bb8) | logic | On heartbeat timeout the websocket sets a plain TimeoutError and does not wake a waiting receive(), which then hangs. | 0/3 |
| aiohttp | [`62173bea`](https://github.com/aio-libs/aiohttp/commit/62173bea1e4e3538d46e6e9b94d727d870d86879) | logic | ClientSession only allows http/https schemes, so ws:// and wss:// URLs are rejected. | 1/3 |
| aiohttp | [`6e8f63cc`](https://github.com/aio-libs/aiohttp/commit/6e8f63cc7fd773276d9226195784f4eb132d5d65) ✓ | logic | Operator precedence: `length > 0 or msg.chunked and not msg.upgrade` and treating any Upgrade header as an upgrade let a request with an unsupported Upgrade skip body parsing. | 2/3 |
| aiohttp | [`7438e8d4`](https://github.com/aio-libs/aiohttp/commit/7438e8d4eaf94c95615695f527cc029e3e7987b0) | logic | The access-log timestamp uses -time.timezone, the standard (non-DST) offset, so times are an hour off during daylight saving time. | 0/3 |
| aiohttp | [`8943d343`](https://github.com/aio-libs/aiohttp/commit/8943d34337c133aa2a33f1fd10a30950d8dcb20e) | logic | After a rejected websocket upgrade, the messages returned by feed_data(message_tail) are discarded, so a pipelined request is dropped. | 0/3 |
| aiohttp | [`bbdffb72`](https://github.com/aio-libs/aiohttp/commit/bbdffb72add609e41877caeadcf908eb5e98fa01) | logic | The parser no longer skips a bare CRLF between requests, so an extra CRLF after a POST body raises BadStatusLine. | 0/3 |
| aiohttp | [`bc24dc15`](https://github.com/aio-libs/aiohttp/commit/bc24dc153cf494c452ec8bc9408cadd0ff214674) | logic | EMPTY_BODY_METHODS is checked against the parsed request's `method` instead of self.method (set only for responses), so a HEAD request's body is ignored on the request parser. | 0/3 |
| aiohttp | [`d9d0b95d`](https://github.com/aio-libs/aiohttp/commit/d9d0b95d9db6a10f10743b189bfd8312552fc134) | logic | Serving a pre-compressed (.gz) file does not disable response compression, so the body is compressed twice. | 0/3 |
| aiohttp | [`f2afa2f0`](https://github.com/aio-libs/aiohttp/commit/f2afa2f054ba9e6c5d142e00233f0073925e7893) | logic | The pure-Python parser builds URL(path) from the raw request target, so a path starting with // is read as a host (authority) and query/fragment are not split. | 0/3 |
| aiohttp | [`3dafd4c7`](https://github.com/aio-libs/aiohttp/commit/3dafd4c7882b0e82a9f0d5aa82e2130966765d55) | performance | IOBasePayload reads min(size, remaining) bytes, i.e. the whole file at once, instead of capping each read at READ_SIZE. | 0/3 |
| aiohttp | [`146905b0`](https://github.com/aio-libs/aiohttp/commit/146905b006e6de6bec5102f8c1a9edc0f53ac2e1) | resource | filter_cookies indexes self._cookies[p] (a defaultdict) for every candidate path, creating an empty entry each time, so memory grows with every new request path. | 0/3 |
| aiohttp | [`2fa8bcd6`](https://github.com/aio-libs/aiohttp/commit/2fa8bcd6b5438b0cb7912b35ff853493bdaebc1b) | resource | _build_middlewares is wrapped in an unbounded functools.cache keyed by handler, so per-request handlers (system routes) make the cache grow without limit. | 0/3 |
| aiohttp | [`493f0679`](https://github.com/aio-libs/aiohttp/commit/493f06797654c383242f0e8007f6e06b818a1fbc) | security | The header-name regex allows bytes 0x80-0xFF and the request line is split on any whitespace (including \n), enabling request smuggling. | 2/3 |
| aiohttp | [`5d19ea5e`](https://github.com/aio-libs/aiohttp/commit/5d19ea5e28ae9a55ef1f33ea820f813bf26a7e57) ✓ | security | normalize_path_middleware can redirect to a path starting with // (a protocol-relative URL), an open redirect. | 0/3 |
| aiohttp | [`a1158c53`](https://github.com/aio-libs/aiohttp/commit/a1158c5389854f9885c30e08b0020e2d7d8a290f) | security | Header names and values are serialised without rejecting CR/LF, allowing response splitting / header injection. | 3/3 |
| aiohttp | [`be027838`](https://github.com/aio-libs/aiohttp/commit/be0278388d206682fb246fbf550f2d003f22cf93) | security | Content-Encoding is matched case-insensitively but the original-case value is stored, so a mixed-case encoding passes the check and is then used unnormalised (CVE-2025-69224 follow-up). | 0/3 |
| aiohttp | [`dab9e879`](https://github.com/aio-libs/aiohttp/commit/dab9e879be5606682a39b9dd378900eba0afd1a4) ✓ | security | FormData accepts a content_type containing CR/LF, allowing multipart header injection. | 3/3 |
| httpx | [`a05ba2e9`](https://github.com/encode/httpx/commit/a05ba2e9148c3f74c80c68a727b7e52b3d751c8c) ✓ | concurrency | Concurrent reads on the same socket stream are not serialised (no read lock), so data can interleave. | 0/3 |
| httpx | [`00e4fdb0`](https://github.com/encode/httpx/commit/00e4fdb05d9ac4a00bbc3713398cc7eba1b45dc4) | logic | Relative URLs are normalised as if absolute, which corrupts their paths before URL.join. | 0/3 |
| httpx | [`321d4aa5`](https://github.com/encode/httpx/commit/321d4aa5097fe7f24cdfed7191c44de589294780) | logic | Headers.update assigns each raw header with __setitem__, so repeated headers in the update overwrite each other and only the last one is kept. | 3/3 |
| httpx | [`4cf74bc4`](https://github.com/encode/httpx/commit/4cf74bc40508f1d22e1159bc93607e9c777e41b2) | logic | headers.items() merges repeated Set-Cookie headers, so only one cookie per response is stored; multi_items() is needed. | 3/3 |
| httpx | [`e53f9959`](https://github.com/encode/httpx/commit/e53f995994d835735f757f63cc763ef641ff8cbc) | logic | ASGITransport passes the percent-encoded path; the ASGI spec requires the decoded path. | 3/3 |
| httpx | [`f9e3ad4c`](https://github.com/encode/httpx/commit/f9e3ad4c162945a04ecc0f96a2156eca5ab39886) | logic | Response.__repr__ has a stray ')' : "<Response [200 OK])>". | 3/3 |
| flask | [`6e46d0cd`](https://github.com/pallets/flask/commit/6e46d0cd3969f6c13ff61c95c81a975192232fed) | api-misuse | sys.exc_clear() does not exist on Python 3 (PyPy3), so __exit__ raises AttributeError. | 0/3 |
| flask | [`ed9775fb`](https://github.com/pallets/flask/commit/ed9775fb77bc2291473c176937326aadd435f73c) | error-handling | An HTTPException from create_url_adapter (e.g. a bad Host header) is not caught, so the request crashes instead of becoming a routing error. | 0/3 |
| flask | [`3666a584`](https://github.com/pallets/flask/commit/3666a584fd24dc14585648f215a82ce1e8b71baa) | logic | A list returned from a view is unpacked like a (body, status, headers) tuple instead of being passed to the response class. | 0/3 |
| flask | [`e6178fe4`](https://github.com/pallets/flask/commit/e6178fe489b7828acc2bb8fd4b56a70b11ab6c6a) | logic | static_folder only strips '/' before os.path.basename, so a trailing backslash (Windows) gives an empty basename and a wrong static URL. | 0/3 |
| jinja | [`065b58fc`](https://github.com/pallets/jinja/commit/065b58fc745e303b104995b101151e56b673f984) ✓ | concurrency | LRUCache.setdefault holds the non-reentrant write lock while calling self[key] = default, which takes the same lock again: deadlock. | 0/3 |
| jinja | [`8df94bd3`](https://github.com/pallets/jinja/commit/8df94bd3447b0432ef41540abe67e5f46920af75) | logic | In async mode the compiled template iterates the parent's async render function with a plain `for` (or `yield from`), which fails. | 0/3 |
| jinja | [`6a754cb8`](https://github.com/pallets/jinja/commit/6a754cb83a6686534dbc088f677f7a1e7ca3971e) | security | A {% set %} block's captured output is not wrapped in Markup when autoescaping is on, so it is escaped/handled inconsistently and can produce XSS. | 0/3 |
| werkzeug | [`092ff47d`](https://github.com/pallets/werkzeug/commit/092ff47d6d48ed084d75283ab25917b94975b939) | concurrency | LocalStack.push appends to the list in place; with contextvars the list object is shared with copied contexts, so pushes leak between contexts. | 0/3 |
| werkzeug | [`026bd27b`](https://github.com/pallets/werkzeug/commit/026bd27bd9eebed9a24f409bd491cc6a69a02b13) | error-handling | TypeConversionDict.get catches KeyError around the type conversion too, so a KeyError raised by the converter is silently turned into the default. | 0/3 |
| werkzeug | [`84b2418f`](https://github.com/pallets/werkzeug/commit/84b2418ff1d7a5a4c5ef48fe59df7c5aa1898e7c) | error-handling | parse_csp_header calls value.split() without handling value=None (header missing), raising AttributeError. | 3/3 |
| werkzeug | [`8adfb35a`](https://github.com/pallets/werkzeug/commit/8adfb35aafcf11059fb2f832665156d037942d71) | error-handling | The try/except wraps the whole cleanup loop, so one unreadable or locked cache file stops the cleanup of all remaining files and the cache keeps growing. | 3/3 |
| werkzeug | [`7326de64`](https://github.com/pallets/werkzeug/commit/7326de64ea7d1ba783bb372144d59e7433113b68) | logic | The client address is put into the %-format string, so an IPv6 scoped address containing '%' breaks the log call. | 1/3 |
| werkzeug | [`e07303d9`](https://github.com/pallets/werkzeug/commit/e07303d989ba023b8edfea0754e6b2d8e4eebaaa) | logic | ProxyMiddleware forwards only the path, dropping the query string. | 3/3 |
| werkzeug | [`f2300208`](https://github.com/pallets/werkzeug/commit/f2300208d5e2a5076cbbb4c2aad71096fd040ef9) | performance | When no boundary is in the buffer, only data up to the last newline is released, so a huge part with few newlines is rescanned again and again (very slow). | 0/3 |
| werkzeug | [`1034edc7`](https://github.com/pallets/werkzeug/commit/1034edc7f901dd645ec6e462754111b39002bd65) ✓ | security | The debugger renders the plaintext traceback without HTML escaping, an XSS. | 0/3 |
| werkzeug | [`2497866d`](https://github.com/pallets/werkzeug/commit/2497866d7eafa64ca5eb4fb3d1747c05036bf318) | security | safe_join rejects '../x' but not a bare '..', so a filename of '..' escapes the base directory. | 1/3 |
| requests | [`24630743`](https://github.com/psf/requests/commit/24630743cecd3d0e9db7bee7e47381dbadf2d789) | concurrency | extract_zipped_paths checks exists() then extracts with nested directories, so concurrent processes race on creating the directories and fail. | 0/3 |
| requests | [`1d7fd6c8`](https://github.com/psf/requests/commit/1d7fd6c8b305351ba34280492fa3a9cf968cfbb8) ✓ | error-handling | `return` inside `finally` in a generator context manager swallows any exception raised in the with-block when value is None. | 0/3 |
| requests | [`38f3f8ec`](https://github.com/psf/requests/commit/38f3f8ecb93cadfac03a6b7b3173018ac829d0cf) | logic | prepend_scheme_if_needed rebuilds the URL without the auth part, so proxy credentials are lost. | 0/3 |
| requests | [`79c4a017`](https://github.com/psf/requests/commit/79c4a017fe341fb989d3a7876cf4e44b87601b58) ✓ | logic | When neither CA-bundle environment variable is set, verify (even a custom path or False-like setting) is overwritten with None. | 3/3 |
| requests | [`8023a01d`](https://github.com/psf/requests/commit/8023a01dba6f7d6c2ae0336c59a368929ef26ac3) | logic | should_bypass_proxies assumes the URL has a hostname; file:/// URLs (hostname None) crash later. | 0/3 |
| requests | [`d3f14af4`](https://github.com/psf/requests/commit/d3f14af44d9460a17c79de19ebdb65b3eec2e534) | logic | get_adapter lowercases the URL but not the mounted prefix, so a prefix with uppercase letters never matches. | 1/3 |
| requests | [`fb230709`](https://github.com/psf/requests/commit/fb230709a8d35d8d2973eab3365cb8f9664cfa90) | logic | Content-Length is computed from the start of the file and the body is rewound to 0, ignoring (and losing) the stream's current position. | 3/3 |
| requests | [`74ea7cf7`](https://github.com/psf/requests/commit/74ea7cf7a6a27a4eeb2ae24e162bcc942a6706d5) ✓ | security | Proxy-Authorization is added to HTTPS (tunnelled) requests on redirect, leaking proxy credentials to the destination. | 2/3 |

</details>

<details>
<summary><b>Go</b>: 47 bugs, caught in 75/141 reviews (logic 24, concurrency 7, security 7, api-misuse 3, resource 3, error-handling 3)</summary>

| Repository | Fix commit | Category | Bug | Caught |
|---|---|---|---|---|
| gin | [`26c3a628`](https://github.com/gin-gonic/gin/commit/26c3a628655cad2388380cb8102d6ce7d4875f3b) | api-misuse | Flush() does an unchecked type assertion to http.Flusher, which panics when the underlying writer does not implement it. | 3/3 |
| gin | [`03e5e05a`](https://github.com/gin-gonic/gin/commit/03e5e05ae089bc989f1ca41841f05504d29e3fd9) ✓ | concurrency | RemoteIP() writes c.engine.trustedCIDRs on every request, a data race between concurrent requests on the shared engine. | 1/3 |
| gin | [`6e320c97`](https://github.com/gin-gonic/gin/commit/6e320c97e83a61df3daa0f28695a736bece3104b) | concurrency | Context.Copy() copies the struct but shares the Params slice's backing array, so a copy used in a goroutine races with the pooled original. | 0/3 |
| gin | [`298ebca6`](https://github.com/gin-gonic/gin/commit/298ebca69107001096eaf81c4b4977b14ffa0e6d) | logic | Set and Get lock c.KeysMutex without initialising it, so a Context whose mutex is nil panics. | 0/3 |
| gin | [`626d55b0`](https://github.com/gin-gonic/gin/commit/626d55b0c02937645c21774cacc021713de88604) | logic | With HandleMethodNotAllowed on and no routes registered, the code indexes an empty trees slice and panics. | 3/3 |
| gin | [`815e1ce2`](https://github.com/gin-gonic/gin/commit/815e1ce281f873c62cdbe05d60b5b2ef9d20ed6b) | logic | initQueryCache dereferences c.Request.URL without checking that c.Request is non-nil, so GetQuery panics on a Context with no request. | 3/3 |
| gin | [`0f951956`](https://github.com/gin-gonic/gin/commit/0f951956d0b8b4b459a2f46bcd4e7118f0306210) | resource | FormFile discards the multipart.File returned by Request.FormFile without closing it, leaking it. | 0/3 |
| gin | [`aabaccbb`](https://github.com/gin-gonic/gin/commit/aabaccbba2b670e3625c9d9e89b4157a47f052b8) ✓ | resource | The static handler opens each file with fs.Open only to check it exists and never closes it, leaking a file descriptor per request. | 3/3 |
| gin | [`4cee78f5`](https://github.com/gin-gonic/gin/commit/4cee78f5382d5245c3652e6c15fee715eec505c3) | security | The X-Forwarded-Prefix header is only query-escaped (with %2F turned back into /) before being used in the redirect location, so a client controls the redirect path. | 3/3 |
| gin | [`a71af9c1`](https://github.com/gin-gonic/gin/commit/a71af9c144f9579f6dbe945341c1df37aaf09c0d) | security | The default logger prints the request path with %s instead of %#v, so a path containing newlines can forge log lines (log injection). | 0/3 |
| gin | [`d8f2d588`](https://github.com/gin-gonic/gin/commit/d8f2d588d7573b3438cfc95b7a47f9ec8966273c) | security | The http.Server created by Run has no ReadHeaderTimeout, so slow clients can hold connections open (slowloris). | 0/3 |
| chi | [`221acf29`](https://github.com/go-chi/chi/commit/221acf29d02b708ec13791ff562888a730bfe6a7) | api-misuse | RouteContext does an unchecked type assertion on the context value, panicking when no chi route context is present. | 3/3 |
| chi | [`12ebe333`](https://github.com/go-chi/chi/commit/12ebe3332f86ee21554ecfbef430bdf376be7f5f) | logic | basicWriter.WriteHeader calls the underlying WriteHeader even when the header was already written ("superfluous WriteHeader call"). | 0/3 |
| chi | [`188a1675`](https://github.com/go-chi/chi/commit/188a1675b7071f85360770e66daab3a51a977eeb) ✓ | logic | decorateFuncCallLine slices with the result of strings.Index without checking for -1, so a stack line without '.' panics with a negative slice index. | 3/3 |
| chi | [`1a6bb108`](https://github.com/go-chi/chi/commit/1a6bb108ccf279c8dac6f9bad857d773b4f9b421) | logic | compressResponseWriter.WriteHeader defers a call to itself (and Write calls it too) instead of the wrapped writer's WriteHeader, so the status code is never passed on correctly. | 0/3 |
| chi | [`1be7ad93`](https://github.com/go-chi/chi/commit/1be7ad938cc9c5b39a9dea01a5c518848928ab65) ✓ | security | RedirectSlashes redirects to "//" + r.Host + path, so a request for //evil.com/ or a forged Host header gives an open redirect. | 3/3 |
| websocket | [`17f40727`](https://github.com/gorilla/websocket/commit/17f407278f13d5b99ca2aebf2102392f5a8fd617) | logic | selectSubprotocol iterates the server's list first, so it picks the server's preferred protocol instead of the client's first acceptable one (RFC 6455 order). | 1/3 |
| websocket | [`873e67e4`](https://github.com/gorilla/websocket/commit/873e67e4d598af0769fdf077ff074dfe82add46a) ✓ | logic | The client requires Upgrade and Connection headers to equal exactly "websocket"/"upgrade", rejecting valid token lists such as "keep-alive, Upgrade". | 2/3 |
| echo | [`647c0b4e`](https://github.com/labstack/echo/commit/647c0b4ec6440d7cd6c11606fd4c7150de1e5436) | api-misuse | bindForm calls NumField on the target type without checking it is a struct, so binding into a non-struct panics. | 1/3 |
| echo | [`88a60e4b`](https://github.com/labstack/echo/commit/88a60e4bac84f616d79e994dfdd64f0d458b5137) | concurrency | Both copy goroutines assign the captured outer `err` variable, a data race. | 2/3 |
| echo | [`a5c75b00`](https://github.com/labstack/echo/commit/a5c75b002d4ff1d0b2886fa675464e675f2ec140) | concurrency | The JWT middleware parses every token into the single shared config.Claims instance, so concurrent requests race and can see each other's claims. | 3/3 |
| echo | [`5c38c3b7`](https://github.com/labstack/echo/commit/5c38c3b770c2e477f17266e09fe77ee07ab70dfe) | error-handling | The recover middleware swallows http.ErrAbortHandler, which is meant to abort the handler and must be re-panicked. | 2/3 |
| echo | [`84b8aaf2`](https://github.com/labstack/echo/commit/84b8aaf24f9aa6ff6aa3d8a0a59418460762dea7) ✓ | error-handling | FormFile defers f.Close() before checking err, so a missing file (f == nil) panics. | 3/3 |
| echo | [`2ee4e03e`](https://github.com/labstack/echo/commit/2ee4e03e0300adceebb3302b3d812aba498c4164) | logic | BindBody compares the Content-Type media type case-sensitively, so "Application/JSON" is not recognised. | 1/3 |
| echo | [`85e521f3`](https://github.com/labstack/echo/commit/85e521f3848b272a5b4fefd496c4846ef32e8476) | logic | Find writes pvalues[len(cn.pnames)-1] without checking pnames is non-empty, so a param node without names panics with index -1. | 0/3 |
| echo | [`8f0d340f`](https://github.com/labstack/echo/commit/8f0d340f34c34f83ffe14d0325adae2072008403) | logic | The default error handler puts the error value itself into the JSON map; most error types marshal to {} so the message is lost (err.Error() is needed). | 3/3 |
| echo | [`98d99d5c`](https://github.com/labstack/echo/commit/98d99d5c8c1376e82247775b14da21d618fbb7dc) | logic | The proxy uses the balancer's target without checking for a nil target or nil URL, so an empty balancer panics. | 0/3 |
| echo | [`a9ede66a`](https://github.com/labstack/echo/commit/a9ede66a5a7196411131beb1ee801e75bbaf7ac6) | logic | The static middleware unescapes URL.Path, which net/http has already decoded, so file names containing '%' are decoded twice. | 0/3 |
| echo | [`ac0a38d9`](https://github.com/labstack/echo/commit/ac0a38d995f1a9075e970be40c71b3fc595dcfee) | logic | RealIP returns the whole X-Forwarded-For value instead of its first (client) address. | 3/3 |
| echo | [`e2133320`](https://github.com/labstack/echo/commit/e2133320c729e74ee8016d2e8628f302f7725bdf) ✓ | resource | proxyRaw starts two copy goroutines but waits for only one result, so the other goroutine leaks. | 3/3 |
| echo | [`1beaf097`](https://github.com/labstack/echo/commit/1beaf09740e7e3ed4f6bfdd753121c03946a1142) | security | path.Clean does not treat backslashes as separators, so on Windows ..\ segments survive and escape the static root. | 0/3 |
| echo | [`d259f883`](https://github.com/labstack/echo/commit/d259f8832452d67e0081bc1f8ab735ea568b28e5) | security | Static serving joins the root with the raw request path, so ../ segments escape the root (directory traversal). | 3/3 |
| echo | [`f09f2bd1`](https://github.com/labstack/echo/commit/f09f2bd14e59a8b4aed7bcd1977305ad2bfb57a2) ✓ | security | The trailing-slash middlewares redirect to the request URI unchanged, so a URI starting with // or \\ redirects off-site (open redirect). | 2/3 |
| nats.go | [`4af26aae`](https://github.com/nats-io/nats.go/commit/4af26aae252213fd14cdddd1aa401829060ed6d0) ✓ | concurrency | Stop() checks `closed` with a load and sets it with a separate store, so two concurrent Stop calls both close s.done and panic. | 3/3 |
| nats.go | [`70761677`](https://github.com/nats-io/nats.go/commit/70761677bef280aa0eaa2a5216a62a75e771301e) | concurrency | LastError reads nc.err without holding nc.mu, a data race with writers. | 3/3 |
| nats.go | [`7337feb9`](https://github.com/nats-io/nats.go/commit/7337feb90aac3ffe535770dc08c7f31e2595fdb7) | concurrency | Barrier holds nc.mu and nc.subsMu (released by defer) while calling the user's f(), which deadlocks if f uses the connection. | 2/3 |
| nats.go | [`16b1ac36`](https://github.com/nats-io/nats.go/commit/16b1ac361acd454f3974fa6f9f6c6c7dfd43ba0a) | error-handling | The subscription result is stored in s.verbSubs before err is checked, so on failure a nil subscription is kept and later used (panic). | 0/3 |
| nats.go | [`16e780e3`](https://github.com/nats-io/nats.go/commit/16e780e321ce2bfca3817f050d1ea9018e8bf0f8) | logic | StreamNames closes the wrong channel (l.streams) on an option error, and checkDrained defers sub.mu.Lock() before checking sub for nil, so a nil sub panics. | 3/3 |
| nats.go | [`2e589141`](https://github.com/nats-io/nats.go/commit/2e5891414537f54827ccdfa4545c19511b4da9de) | logic | Reconnect stats (didConnect, reconnects) are reset before processConnectInit succeeds, so a failed reconnect attempt still clears them. | 1/3 |
| nats.go | [`bb44db14`](https://github.com/nats-io/nats.go/commit/bb44db141754eee67935751457e7afac4c6926f7) | logic | Closing the connection closes every subscription's channel, including channels passed in by the user for ChanSubscribe, so the user's later close or send panics. | 0/3 |
| nats.go | [`c68c4de4`](https://github.com/nats-io/nats.go/commit/c68c4de4fc2ce3834956a2487859d1eaf28a2942) ✓ | logic | matchEndpointSubject returns true when the endpoint subject is only a prefix of the subject (e.g. "foo" matches "foo.bar"). | 0/3 |
| nats.go | [`d8b74967`](https://github.com/nats-io/nats.go/commit/d8b749672aefbf62e5baaa8484031196778f5c59) | logic | The CLOSE frame status and body are read from buf at the old reader position instead of from the returned payload, which can be out of range and panic. | 3/3 |
| cobra | [`746ef071`](https://github.com/spf13/cobra/commit/746ef07158728502482cea9f880a6f4b21ef29a9) | logic | trimmedArgs := args[:len(args)-1] shares the caller's backing array, so a later append("--") overwrites the caller's last element (os.Args). | 0/3 |
| cobra | [`7aeaa2cc`](https://github.com/spf13/cobra/commit/7aeaa2cce6ae7e18d2a6ee597b60ee137e999bd9) | logic | SetOutput stores a pointer to the io.Writer parameter, so after SetOutput(nil) the field is non-nil and getOut returns a nil writer instead of the default. | 3/3 |
| cobra | [`7b2c5ac9`](https://github.com/spf13/cobra/commit/7b2c5ac9fc04fc5efafb60700713d4fa609b777b) | logic | ParseFlags calls c.flagErrorBuf.Len() without creating the buffer first, so a command whose buffer is nil panics. | 0/3 |
| cobra | [`7bb5276f`](https://github.com/spf13/cobra/commit/7bb5276f5fdb799f19d44c04f74b2f39f20f2ce2) | logic | validateCmdName looks at the next rune after a trailing '-' or '_' without checking it is the last one, so a name ending in '-' indexes past the end. | 0/3 |
| cobra | [`8e6aca41`](https://github.com/spf13/cobra/commit/8e6aca418259328c7df4a50f8c3bf6d559cc6759) | logic | The man/markdown file path is built as dir + name without a separator, so a dir without a trailing slash writes to the wrong place. | 3/3 |

</details>

<details>
<summary><b>JavaScript / TypeScript</b>: 48 bugs, caught in 63/144 reviews (logic 18, security 13, error-handling 6, performance 5, resource 4, api-misuse 2)</summary>

| Repository | Fix commit | Category | Bug | Caught |
|---|---|---|---|---|
| axios | [`252876c2`](https://github.com/axios/axios/commit/252876c2c0a1976861497a0c315a929a710094ff) | error-handling | The XHR adapter sets no onerror handler, so a network error never rejects the promise (the request hangs). | 0/3 |
| axios | [`a446b39b`](https://github.com/axios/axios/commit/a446b39b19c8b570214a4158520c5ddd5b020366) ✓ | logic | toString wraps the encoder in a regular function, so encoder.call(this, ...) gets the wrong `this` (not the params instance). | 0/3 |
| axios | [`b1c37860`](https://github.com/axios/axios/commit/b1c378606f09a38d7e6713595add07676882b8f2) | logic | mergeConfig copies url/method/params/data from config2 even when they are undefined, wiping values from config1. | 1/3 |
| axios | [`d4f7df4b`](https://github.com/axios/axios/commit/d4f7df4b304af8b373488fdf8e830793ff843eb9) | logic | getSetCookie reads this["set-cookie"] directly, missing the header when it was stored under different casing. | 2/3 |
| axios | [`f2dc4495`](https://github.com/axios/axios/commit/f2dc4495472071d3ed9a5637f35660226c8e44c6) | logic | parseProtocol's regex /^([-+\w]{1,25})(:?\/\/\|:)/ makes the colon optional, so "host//path" is parsed as protocol "host". | 0/3 |
| axios | [`0ece97c7`](https://github.com/axios/axios/commit/0ece97c7a949eca32af6aed1e4be08f01ad20e9f) ✓ | performance | The maxContentLength check runs Buffer.concat over every chunk received so far on each 'data' event, quadratic in the response size. | 3/3 |
| axios | [`5b457116`](https://github.com/axios/axios/commit/5b457116e31db0e88fede6c428e969e87f290929) | performance | trim() uses /^\s*/ and /\s*$/, which backtrack catastrophically on long whitespace runs (ReDoS). | 0/3 |
| axios | [`5e7ad38f`](https://github.com/axios/axios/commit/5e7ad38fb0f819fceb19fb2ee5d5d38f56aa837d) | performance | combineURLs strips trailing slashes with /\/+$/, which backtracks quadratically on long runs of '/' (ReDoS). | 0/3 |
| axios | [`17b90d0b`](https://github.com/axios/axios/commit/17b90d0be692f1704e4623731163285b0480520f) | security | mergeConfig reads config1[prop]/config2[prop] without an own-property check, so values injected on Object.prototype (prototype pollution) are merged into the request config. | 2/3 |
| axios | [`3c0c11ca`](https://github.com/axios/axios/commit/3c0c11cade045c4412c242b5727308cff9897a0e) ✓ | security | formDataToJSON builds nested objects from field names without rejecting '__proto__', allowing prototype pollution. | 3/3 |
| axios | [`688826fa`](https://github.com/axios/axios/commit/688826facdf0c51073bf5712432ff0fc3b396db6) | security | Header values are not stripped of CR/LF, allowing header injection. | 0/3 |
| axios | [`6b6b605e`](https://github.com/axios/axios/commit/6b6b605eaf73852fb2dae033f1e786155959de3a) | security | The http adapter resolves URLs against 'http://localhost' and treats '//host' as relative, so a protocol-relative URL reaches an attacker-chosen host (SSRF, CVE-2024-39338). | 0/3 |
| axios | [`75873270`](https://github.com/axios/axios/commit/75873270a59bd5d895322eee145738e95fb89258) | security | A multipart part's Content-Type is built from value.type without removing CR/LF, allowing header injection in the form body. | 3/3 |
| axios | [`96ee232b`](https://github.com/axios/axios/commit/96ee232bd3ee4de2e657333d4d2191cd389e14d0) ✓ | security | The XSRF token header is attached whenever withCredentials is set, even for cross-origin URLs, leaking the token to other sites (CVE-2023-45857). | 3/3 |
| axios | [`a9a3b5e2`](https://github.com/axios/axios/commit/a9a3b5e22b1e1d577d52ec636be6f690ebd2d655) | security | transformRequest sends typedArray.buffer, the whole underlying (possibly pooled) ArrayBuffer, so bytes outside the view - other data - are sent. | 3/3 |
| express | [`58553394`](https://github.com/expressjs/express/commit/5855339455a7f60774bef4166829e742a5056fa8) | logic | res.cookie treats a maxAge key that is null/undefined as set, producing an Invalid Date / NaN expiry. | 0/3 |
| express | [`2f64f68c`](https://github.com/expressjs/express/commit/2f64f68c37c64ae333e41ff38032d21860f22255) ✓ | security | Extended query parsing uses qs with allowPrototypes: true, so query keys can overwrite Object.prototype properties (prototype pollution). | 3/3 |
| fastify | [`fa2b5d82`](https://github.com/fastify/fastify/commit/fa2b5d8206ae2ae8016e08444c2b4adbfcf6d316) | api-misuse | The 503 response while closing always sets a Connection header, which is not allowed on HTTP/2 and makes writeHead throw. | 1/3 |
| fastify | [`3e2c7822`](https://github.com/fastify/fastify/commit/3e2c78225630d348771984db7d3a111bcf773936) | error-handling | A body-parser error is replaced by `new Error(err.message)`, losing the original error's stack, type and properties. | 0/3 |
| fastify | [`7cdc9035`](https://github.com/fastify/fastify/commit/7cdc90354225671b05b4d307a9f611aff861be48) | error-handling | Payload serialization is not wrapped in try/catch, so a serializer error throws out of the reply instead of reaching the error handler. | 3/3 |
| fastify | [`8ddd4fa8`](https://github.com/fastify/fastify/commit/8ddd4fa85629b6907ef2d262c2dde0081568dee2) | error-handling | _addHook is called inside the after() callback without a try/catch, so an exception it throws escapes instead of being passed to done(err) and app.ready() never rejects. | 2/3 |
| fastify | [`1e123db5`](https://github.com/fastify/fastify/commit/1e123db5e0519f06e935c568aaf5bd1ae55a68d2) ✓ | logic | `Number(options.pluginTimeout) \|\| default` treats an explicit timeout of 0 (disabled) as unset and uses the default. | 3/3 |
| fastify | [`5e86f820`](https://github.com/fastify/fastify/commit/5e86f8205640ea7b8022f7313b9d025b39f81afe) ✓ | logic | reply.code accepts 600 because the upper bound check is > 600 instead of > 599. | 1/3 |
| fastify | [`b4db85b6`](https://github.com/fastify/fastify/commit/b4db85b665ac99a809c633b7564d49c8a4c2c5c9) | logic | buildRouterOptions uses the caller's routerOptions object directly and then mutates it, so options leak between Fastify instances that share it. | 0/3 |
| fastify | [`3b0f7699`](https://github.com/fastify/fastify/commit/3b0f76993d51f8db662814c693f4ebea8d97cc95) | performance | The unanchored keyValuePairsReg can start a match at every position, so malformed Content-Type parameters cause quadratic backtracking. | 0/3 |
| fastify | [`8b9c07b6`](https://github.com/fastify/fastify/commit/8b9c07b645a8156c23a1d2619267fc84ea879250) | resource | socket._meta keeps a reference to the request/reply after the response, so keep-alive connections retain them (memory leak). | 0/3 |
| undici | [`20b308e1`](https://github.com/nodejs/undici/commit/20b308e131976da60936ce692295b5c7f2af77b2) | logic | cloneResponse checks `response.body !== null`, so an undefined body is passed to cloneBody and crashes. | 0/3 |
| undici | [`2a368b2b`](https://github.com/nodejs/undici/commit/2a368b2bb31ce7d05d593bcfee1b212ab7218906) ✓ | logic | `typeof err === 'object'` is also true for null, so aborting with a null reason calls Error.captureStackTrace(null) and throws. | 1/3 |
| undici | [`84235c62`](https://github.com/nodejs/undici/commit/84235c62e0fe7494cec13f81d5732db0859df417) | logic | The 64-bit WebSocket payload length is computed as (upper << 8) + lower and only the upper word is range-checked, so lengths are wrong and the size limit can be bypassed. | 3/3 |
| undici | [`c8d50b4a`](https://github.com/nodejs/undici/commit/c8d50b4a820002f7f47795e5c6b5606ad82bdde7) | logic | content-length is parsed with parseInt, which accepts values like "12abc" or "1e3", so malformed lengths are sent. | 0/3 |
| undici | [`ece771c7`](https://github.com/nodejs/undici/commit/ece771c7689c94e259a1592855d6bf184978072e) ✓ | logic | The multipart header parser checks for CRLF with && instead of \|\|, so a lone CR or LF is taken as the end of the line (and the "expected CRLF" check passes wrongly). | 3/3 |
| undici | [`fa9fd906`](https://github.com/nodejs/undici/commit/fa9fd9066569b6357acacffb806aa804b688c9d8) | logic | A typed-array part is added as element.buffer, ignoring byteOffset/byteLength, so the File contains the whole backing buffer. | 3/3 |
| undici | [`f2324e54`](https://github.com/nodejs/undici/commit/f2324e549943f0b0937b09fb1c0c16cc7c93abdf) | performance | headerValueNormalize trims with /^[\r\n\t ]+\|[\r\n\t ]+$/g, which backtracks quadratically on long whitespace runs (ReDoS). | 0/3 |
| undici | [`b04e3cbb`](https://github.com/nodejs/undici/commit/b04e3cbb569c1596f86c108e9b52c79d8475dcb3) | resource | The decompress interceptor builds one decompressor per listed Content-Encoding with no limit, so a response with a long encoding chain exhausts CPU and memory. | 0/3 |
| undici | [`354a151f`](https://github.com/nodejs/undici/commit/354a151f615f03d72f6aff02f3ad18a7e99a72b5) | security | Header values coerced with a template literal are not checked for CR/LF or other invalid characters, allowing header injection. | 2/3 |
| undici | [`68057466`](https://github.com/nodejs/undici/commit/6805746680d27a5369d7fb67bc05f95a28247d75) ✓ | security | On a redirect to an unknown origin, Proxy-Authorization is not removed (only Authorization and Cookie), leaking proxy credentials. | 3/3 |
| undici | [`77594f92`](https://github.com/nodejs/undici/commit/77594f923cef4c27ee0bad365e7b4c44a199edae) | security | The upgrade option is written into the request without validating it as a header value, so CR/LF in it injects headers or a second request. | 0/3 |
| undici | [`a2eff054`](https://github.com/nodejs/undici/commit/a2eff05401358f6595138df963837c24348f2034) | security | A user-supplied Host header value is used without checking for invalid characters (CR/LF), allowing header injection. | 0/3 |
| undici | [`e041de35`](https://github.com/nodejs/undici/commit/e041de359221ebeae04c469e8aff4145764e6d76) | security | On a cross-origin redirect only Authorization is removed; Cookie (and Host) headers are forwarded to the new origin. | 0/3 |
| got | [`0238069a`](https://github.com/sindresorhus/got/commit/0238069ad405c86ced7819fb268d1871c5d048e9) | logic | `Number(content-length) \|\| undefined` turns a Content-Length of 0 into undefined, so progress reports an unknown total. | 3/3 |
| got | [`99e38358`](https://github.com/sindresorhus/got/commit/99e38358dbea378cd4bdff4f30d2ee224189ed78) | logic | path is built as `${url.pathname}${url.search}`; with a legacy-parsed URL search is null, so "null" is appended to the path. | 0/3 |
| got | [`cbc89029`](https://github.com/sindresorhus/got/commit/cbc890292f406fcbde0b48663d46b510d842694c) | logic | The afterResponse check requires a truthy response.body, so a valid empty-string (or 0/false) body is rejected as an invalid return value. | 3/3 |
| ky | [`92ef60e2`](https://github.com/sindresorhus/ky/commit/92ef60e2eea5b2a1aa5999937a7536924407ce00) | api-misuse | The custom fetch is called as this.#options.fetch(...), so a native window.fetch is invoked with the options object as `this` and throws "Illegal invocation". | 3/3 |
| ky | [`0f2e2817`](https://github.com/sindresorhus/ky/commit/0f2e28172c3f29c5cc97caed7e160efb23ca4b20) | error-handling | If the custom fetch throws synchronously, the .then(clearTimeout) chain never runs, so the stale timer later aborts the retried request. | 2/3 |
| ky | [`87c94fd5`](https://github.com/sindresorhus/ky/commit/87c94fd5faebd26f637b93dfad58f92b28cf7073) | error-handling | The stream's read() recursion is not awaited, so an exception thrown by onDownloadProgress becomes an unhandled rejection instead of erroring the stream. | 1/3 |
| ky | [`89508640`](https://github.com/sindresorhus/ky/commit/895086407b7165eb4d46cce470a3ffa27a23bac7) | logic | normalizeRequestMethod only uppercases methods given in lowercase, so mixed-case standard methods ("Post") are sent as-is. | 0/3 |
| ky | [`30450d89`](https://github.com/sindresorhus/ky/commit/30450d89f886c743e7acfa8f1bff156f473f893f) | resource | timeout() starts a timer that is never cleared when the request settles first, keeping Node.js alive until it fires. | 3/3 |
| ky | [`30e7afda`](https://github.com/sindresorhus/ky/commit/30e7afda475cc3b7783f1eb23b148014731868e7) | resource | Body shortcuts clone the response and read the clone, leaving the original response body unread, so it is buffered and never released. | 0/3 |

</details>

