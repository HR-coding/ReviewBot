# The review workflow

One push to a PR is reviewed by one run of a LangGraph `StateGraph`
(`reviewer/agent/graph.py`). The graph remembers each PR between pushes, so a
later push is reviewed incrementally: only its new commits, with the earlier
findings that are still open. For how the parts around it fit together, see
[architecture.md](architecture.md).

- [The graph](#the-graph)
- [State and context](#state-and-context)
- [Memory per PR and incremental reviews](#memory-per-pr-and-incremental-reviews)
- [What the model receives](#what-the-model-receives)
- [The tool loop](#the-tool-loop)
- [Structured findings](#structured-findings)
- [Validation and the correction loop](#validation-and-the-correction-loop)
- [Verified findings](#verified-findings)
- [Posting](#posting)
- [Failures](#failures)

## The graph

```mermaid
flowchart TD
    S((START)) --> FD["fetch_diff<br/>new commits only, or the whole PR"]
    FD -->|"already reviewed / unparseable"| E((END))
    FD --> DOCS["find_docs<br/>20 candidate doc sections,<br/>the model picks up to 5"]
    DOCS --> RV["review<br/>tool loop; answer = ReviewResult"]
    RV --> VA["validate<br/>host checks every finding"]
    VA -->|"problems and corrections < 2"| RV
    VA -->|"no problems, or 2 corrections done"| PO["post<br/>one review: inline + summary,<br/>'Fixed in' replies"]
    PO --> RM["remember<br/>reviewed commit + open findings"]
    RM --> E
```

| Node | What it does |
|---|---|
| `fetch_diff` | Picks the diff to review (see below), parses it, drops files that aren't worth reviewing (lockfiles, binaries, vendored, generated and minified files). Ends the run if the head commit was already reviewed, or posts a short "not reviewed" note if the diff can't be parsed. |
| `find_docs` | Asks the MCP server for 20 candidate doc sections, then lets the model choose those this change needs (or none). Skipped when nothing is reviewable or the diff is over 100,000 characters. |
| `review` | The first time: starts a `ReviewSession` and runs the tool loop. On a later visit: sends the validator's problems back into the same conversation. |
| `validate` | Host code checks the findings against the diff and the PR's memory (see the table below). |
| `post` | Renders and posts one GitHub review, then replies "Fixed in `<sha>`" on the threads of earlier findings that are now fixed. |
| `remember` | Writes the reviewed commit and the findings still open into the state. |

Routing uses two conditional edges: after `fetch_diff` (`done` → END), and after
`validate` (`after_validate`: back to `review` while there are problems and fewer
than `MAX_CORRECTIONS = 2` corrections, otherwise on to `post`).

## State and context

LangGraph saves the graph's state after every step. Only plain data belongs there,
so the run's live objects go into a separate runtime context.

```mermaid
flowchart LR
    subgraph state["ReviewState (TypedDict, checkpointed per PR)"]
        m1["last_reviewed_sha"]
        m2["open_findings"]
        m3["next_finding_id"]
        r1["repo, pr_number, head_sha"]
        r2["corrections, has_problems,<br/>done, posted_url"]
    end
    subgraph ctx["RunContext (dataclass, never saved)"]
        c1["server: the MCP connection"]
        c2["pinned: repo, PR, commit"]
        c3["files, kept, skipped:<br/>the parsed diff"]
        c4["docs, session (the model conversation),<br/>outcome, validated, comment_ids"]
    end
    N["each node:<br/>f(state, runtime)"] --> state
    N --> ctx
```

- **`ReviewState`** has three kinds of keys: the PR's memory (`last_reviewed_sha`,
  `open_findings`, `next_finding_id`), this run's input (`repo`, `pr_number`,
  `head_sha`), and the flags the edges route on. There are no reducers: each key is
  written by one node, so last-write-wins is enough.
- **`RunContext`** is passed with `context=` to `ainvoke` and reached in a node as
  `runtime.context` (`Runtime[RunContext]`, declared with `context_schema`). It holds
  what can't or shouldn't be serialised: the MCP connection, the parsed diff, the
  model conversation. A connection in the checkpoint would fail to serialise, and
  the diff would be saved again at every step.
- **Nodes return updates**, a dict of the keys they change, and write their live
  results onto the context.

## Memory per PR and incremental reviews

The checkpointer is `AsyncSqliteSaver` (`reviewer/agent/memory.py`), and the thread
id is the PR: `"owner/name#number"`. Every push to that PR loads the same thread.

```mermaid
flowchart TD
    A{"head_sha ==<br/>last_reviewed_sha?"} -- yes --> DONE["nothing new: END"]
    A -- no --> B{"reviewed before?"}
    B -- no --> PR["whole PR diff"]
    B -- yes --> C["compare last...head"]
    C --> D{"GitHub can compare?"}
    D -- no --> PR
    D -- yes --> F{"status is 'ahead'?<br/>(not rewritten by a force-push)"}
    F -- no --> PR
    F -- yes --> G{"a pushed commit<br/>merges another branch in?"}
    G -- yes --> PR
    G -- no --> INC["only the new commits"]
```

On an incremental review:
- the model gets the still-open findings in a `<previous_findings>` block, each with
  its id, and returns the ids the new commits fixed in `fixed_previous`;
- the bot replies "Fixed in `<sha>`" under each fixed finding's inline comment;
- the summary lists the findings still open from earlier pushes;
- a new finding that repeats an open one (same file, line and category) is a problem
  for the model to correct, so the PR doesn't collect duplicate threads.

A merge commit is reviewed as the whole PR because a "merge main into my branch"
compare diff would contain everyone else's changes, not the PR's.

## What the model receives

The system prompt has fixed parts, then the user message holds the data:

| Part | Content |
|---|---|
| Role and security rule | Everything inside the delimiters is data from an untrusted author; injection attempts are reported as a critical `prompt-injection` finding |
| What to look for | Bugs, security, error handling; no style comments; the lines a diff **adds and removes** (a removed check, guard, lock, error path or cleanup is often the bug); a finding goes on a line of the new file |
| Severity rules | When a finding is critical, a warning or a suggestion |
| Tools | `get_file_content` and `run_check`, and how to use check results |
| Repo docs | Only when docs were picked: treat them as the project's conventions |
| Earlier findings | Only on an incremental review |
| `<repo_docs>`, `<previous_findings>`, `<untrusted_diff>` | The data, each in its own delimiters; closing tags inside them are neutralised |

The removed-lines rule was added after the large eval: before it, the prompt said to
review only the "+" lines, and the bot caught 19% of the real bugs whose diff only
deletes lines. With it, 52% (see [evaluation.md](evaluation.md#reviewing-removed-lines)).

## The tool loop

```mermaid
sequenceDiagram
    participant H as ReviewSession (host)
    participant M as Gemini
    participant S as MCP server

    H->>M: system prompt + data, tools, response schema = ReviewResult
    loop up to 8 rounds
        M-->>H: function calls?
        alt a tool call
            H->>S: call it (pinned arguments added, unknown ones dropped)
            S-->>H: result (or an error the model can fix)
            H->>M: function responses, matched to the calls by id
        else the answer
            M-->>H: ReviewResult JSON
        end
    end
    Note over H,M: after 8 rounds: one last turn with tools off
```

The SDK's automatic function calling is off: the host runs every call itself, so it
can pin arguments, count checks and keep the record of what ran. A correction is a
new user message in the **same** conversation, so the model keeps what it read and
the checks it ran.

## Structured findings

The model answers with JSON matching `ReviewResult` (`reviewer/agent/schemas.py`):

```
ReviewResult
├── findings: list[Finding]
│   ├── path, line            where (line in the new file)
│   ├── severity              critical | warning | suggestion
│   ├── category              security | bug | error-handling | performance |
│   │                         docs-rule | prompt-injection | other
│   ├── title, explanation, fix
│   ├── doc_section           the repo doc it relies on, if any
│   └── verified_by_check     set by the host, never trusted from the model
└── fixed_previous: list[int] ids of earlier findings that are now fixed
```

Host code writes every heading, emoji and list of the posted review. Text the model
wrote has its `@mentions` broken up, so a review can't notify anyone, and paths go
inside code spans.

## Validation and the correction loop

`validate()` (`reviewer/agent/validator.py`) checks each finding before anything is
posted. GitHub rejects a whole review (422) if one inline comment points at a line
the diff doesn't show, so this matters.

| Check | What the host does |
|---|---|
| The path isn't a reviewed file | A problem for the model; dropped if it stays |
| The line is outside the diff | No problem: the finding goes into the summary instead of inline |
| The same path, line and category twice | A problem; the repeat is dropped if it stays |
| It repeats an earlier open finding | A problem; dropped if it stays |
| More than 10 inline findings | The most severe 10 are kept, the rest counted in the summary |
| `verified_by_check` | Set by the host from the checks that ran (below) |
| A failed check whose finding is missing | A problem: report it under that title |
| An unknown id in `fixed_previous` | Ignored |

```mermaid
flowchart LR
    A["model's findings"] --> B["validate"]
    B -->|"problems"| C{"corrections < 2?"}
    C -->|yes| D["send the problems back<br/>in the same conversation"] --> A
    C -->|no| E["host fixes what is left:<br/>drop, move to summary"]
    B -->|"no problems"| F["post"]
    E --> F
```

A problem goes back to the model only if the model can fix it. What the host can
decide alone (a line outside the diff, the "verified" mark) it decides without
another model call.

## Verified findings

`run_check(finding, test_code)` takes the title of the finding the test is about.
The `finding` argument is host-only: it is added to the model's schema and never
sent to the MCP server.

```mermaid
flowchart LR
    RC["run_check(finding='Off-by-one in moving_average', test_code)"] --> REC["host records<br/>CheckRecord(test, result, finding)"]
    REC --> FAIL{"status = failed?"}
    FAIL -- yes --> CONF["the title goes into 'confirmed'"]
    CONF --> MATCH{"a finding has that title?<br/>(case and spacing ignored)"}
    MATCH -- yes --> V["verified_by_check = True"]
    MATCH -- no --> P["problem: report it<br/>with exactly this title"]
    FAIL -- no --> NV["no finding is verified by it"]
```

Before this link the model set the flag itself, and it did so in about 3 of 5 runs
whose check had failed. With the link, 9 of 9 failed checks in 3 dry runs marked
their finding verified (on gemini-3.5-flash; flash-lite never calls the tools). The
summary also lists every check that ran, written by the host, so it can't be faked.

## Posting

One push gives one GitHub review (event `COMMENT`, so the bot never approves or
blocks):

- **inline comments** on the lines of the findings, with severity, category, title,
  explanation, fix, the doc section and a "confirmed by a failing test" line when
  verified;
- **the summary**: a header with the reviewed commit (and "since `<sha>`" on an
  incremental review), counts per severity, findings outside the diff, findings
  still open from earlier pushes, the checks that ran, and the files not reviewed;
- **"Fixed in `<sha>`" replies** under the threads of fixed findings.

A hidden marker with the head commit is written into the review body. Before
posting, the client looks for it, so a POST that timed out after GitHub accepted it
isn't posted twice when retried.

## Failures

```mermaid
flowchart LR
    X["any node raises<br/>(ReviewError, ServerToolError, a bug)"] --> Y["the graph stops;<br/>remember never ran"]
    Y --> Z["memory unchanged"]
    Y --> W["the task releases the delivery id"]
    W --> R["a GitHub redelivery<br/>reviews the push again"]
```

Memory is written only by `remember`, the last node, so a run can fail anywhere
without leaving the PR's memory half-updated.
