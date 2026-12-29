# LangGraph multi-agent pipeline: what happens when one agent fails?

A **planner** splits a task into three subtasks, **three workers** run them **in parallel**, and a
**judge** reviews the output. The point of the repo is not the happy path. It runs fifteen
scenarios that break one agent in different ways (a worker, the planner or the judge) and
shows, with timestamps and call counts, what LangGraph does in each case and which defense
fixes it.

![worker-2 crashes mid-run; a second process resumes the run from SQLite and only worker-2 and the judge run again](docs/demo.gif)

*Scenario `crash` with `--db`: worker-2 crashes while workers 1 and 3 finish, the process exits,
and a new process picks the run up from the SQLite checkpoint. Real output from the offline stub,
redrawn by [`scripts/make_gif.py`](scripts/make_gif.py).*

```
            +-----------+
 START ---> |  planner  |   down? -> built-in template plan
            +-----------+
                  | Send x3  (fan-out, same superstep = parallel)
     +------------+------------+
     v            v            v
 [worker-1]   [worker-2]   [worker-3]      down? -> failure record
     +------------+------------+
                  v  (fan-in: judge runs once, after all branches)
            +-----------+    revise: Send(failed / low-score subtasks)
            |   judge   | ------------------------------+
            +-----------+   down? -> rule-based checks  v
              |                                  [fallback_worker]
              v  approve / approve_unreviewed /         |
             END  approve_degraded / reject  <-- judge <+

 Every node: RetryPolicy for transient errors; once retries run out, the same fallback.
```

The compiled graph, as LangGraph draws it (`graph.get_graph().draw_mermaid()`). Dashed edges
are conditional: `planner -.-> worker` is the `Send` fan-out, `judge -.-> fallback_worker` is the
recovery round, and `human_review` is the pause for a person (scenario 13).

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	planner(planner)
	worker(worker)
	fallback_worker(fallback_worker)
	judge(judge)
	human_review(human_review)
	__end__([<p>__end__</p>]):::last
	__start__ --> planner;
	fallback_worker --> judge;
	human_review -.-> __end__;
	human_review -.-> fallback_worker;
	judge -.-> __end__;
	judge -.-> fallback_worker;
	judge -.-> human_review;
	planner -.-> worker;
	worker --> judge;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

python -m pipeline                          # all 15 scenarios, offline stub LLM
python -m pipeline --scenario judge_down    # just one
python -m pipeline --scenario degraded --report   # also print the final report
python -m pipeline --scenario human --human accept  # answer the pause yourself
python -m pipeline --scenario crash --db runs.sqlite  # crash, exit, then resume in a new process
pytest                                      # behavior tests for every scenario
```

No API key is needed: by default the agents run on a deterministic offline stub, so the
failure behavior is reproducible. To use real Claude models for the planner, workers and judge:

```bash
export ANTHROPIC_API_KEY=...    # PowerShell: $env:ANTHROPIC_API_KEY="..."
python -m pipeline --llm claude --scenario recover
```

The Claude backend (`ClaudeLLM` in `src/pipeline/llm.py`) uses the official Anthropic SDK with
structured outputs (`messages.parse` + Pydantic) for the plan and the judge's scores, and
`claude-opus-5-5` by default (`PIPELINE_MODEL` overrides it). Failures are still *injected* by
the fault injector, so the scenarios behave the same with either backend.

### Watch it in LangGraph Studio

`langgraph.json` registers each of the fifteen scenarios as its own graph, so you can watch the
planner fan out to three workers, see a worker fail, and follow the recovery round step by step:

```bash
pip install -e . "langgraph-cli[inmem]"
langgraph dev            # then open the Studio link it prints
```

Pick a scenario (`recover`, `judge_down`, ...) in the graph dropdown and send any task as input,
for example `{"task": "Plan an AI rollout for a 40-person firm"}`. Notes:

- It runs on the offline stub by default, so opening Studio costs nothing. Set
  `PIPELINE_LLM=claude` before `langgraph dev` to run the agents on Claude.
- Faults are counted per thread, so every run of a scenario fails the same way: in `transient`,
  worker-2 is rate limited twice on each new run, not just the first one.
- `crash` uses the naive graph, so the run ends with the error and Studio shows the checkpoint
  it left. The server cancels the other two workers as soon as worker-2 fails (`CancelledError`),
  where the CLI lets them finish and then throws their results away; either way nothing from
  that step is saved. Studio has no "fix the backend" step, so the resume is shown by the CLI.
- `human` is the one to try in Studio: the run stops at `human_review` and shows the judge's
  question with the options `retry`, `accept` and `cancel`. Answer it there to resume the run.
- The server takes its own persistence, so these graphs compile without the `InMemorySaver`
  the CLI uses.

Checked locally with `langgraph dev` (langgraph-api 0.20.3): the first thirteen graphs load; `recover`,
`transient` (twice), `judge_down` and `hung` end `approve`, `approve`, `approve_unreviewed` and
`approve`; `crash` stops with worker-2's `PermanentAgentError`; `human` pauses at `human_review`,
and resuming it with `retry` gives `approve`, with `accept` gives `approve_degraded`.
`breaker` was added later and only checked by the tests, not in a live `langgraph dev`. Its
breaker lives as long as the server, on the real clock: start it a few times to see it open,
and wait out the 30 s cooldown for the probe (its backend never recovers there, so the probe
fails and the breaker opens again). `flawed` was also added later and only checked by the tests.

## The fifteen scenarios

| # | Scenario | What breaks | What LangGraph does | Defense shown | Final verdict |
|---|----------|-------------|---------------------|---------------|---------------|
| 1 | `happy` | nothing | 3 workers overlap in one superstep | - | approve |
| 2 | `transient` | worker-2 gets HTTP 429 twice | only that branch is retried | `RetryPolicy(retry_on=TransientAgentError)` | approve |
| 3 | `crash` | worker-2's tool is down, nothing catches it | **whole superstep aborts, `invoke()` raises, judge never runs** | checkpointer + resume: only worker-2 re-runs | approve (after resume) |
| 4 | `recover` | same as 3, but the node catches it | run continues with a failure record | judge re-dispatches to `fallback_worker` | approve |
| 5 | `bad_output` | worker-3 returns a non-answer, nothing raises | nothing - the graph thinks it worked | judge's quality gate sends it back with feedback | approve |
| 6 | `degraded` | worker-2 **and** the fallback fail | - | judge accepts 2/3 and names the gap | approve_degraded |
| 7 | `reject` | 2 of 3 workers and the fallback fail | - | judge refuses to ship below the minimum | reject |
| 8 | `retries_exhausted` | worker-2 is rate limited on *every* attempt | `RetryPolicy` gives up after 3 and would re-raise (= scenario 3) | the node counts its attempts and turns the last failure into a failure record; fallback worker covers it | approve |
| 9 | `planner_down` | the planner's model call fails | nothing to degrade to: no plan, no work | built-in template plan; the report says the plan wasn't tailored | approve |
| 10 | `judge_down` | the LLM judge fails every round (and worker-3 returns junk) | without a fallback, finished work is thrown away | rule-based checks still catch the junk and trigger the fallback worker, but the verdict is marked unreviewed | approve_unreviewed |
| 11 | `inconsistent` | worker-3 writes a fluent plan full of placeholders (`[Tool X]`) that ignores the other sections | nothing - the graph thinks it worked | judge scores sections *against each other*; the fallback worker gets the sections that passed as context | approve |
| 12 | `hung` | worker-3's call never returns: no error, no answer | nothing raises, so the judge (which runs only after every branch) would wait forever | a 2 s deadline per worker call turns the hang into a timeout: retried, then the fallback worker covers it | approve |
| 13 | `human` | 2 of 3 workers and the fallback's first try fail, so the judge would reject | without a person in the loop the run just ends with `reject` | `interrupt()` pauses the run in the checkpoint and asks a person: retry, accept or cancel; the answer resumes it with `Command(resume=...)` | approve (after `retry`) |
| 14 | `breaker` | worker-2's backend is down for four runs in a row (every call fails) | each new run retries the dead backend 3 times from scratch | a circuit breaker shared across runs: after 2 failed runs it skips the call (straight to the fallback); after a 30 s cooldown one probe, with no retries, finds it back and closes it | approve |
| 15 | `flawed` | worker-3 writes a good section with one wrong figure; the judge spots it but still scores it 7/10 | nothing - the section passed, so nothing is redone | the judge's notes on approved sections are printed in the report, above the text, and the verdict line points to them | approve, with notes |

### Real output: the crash scenario

`python -m pipeline --scenario crash` (offline stub, 0.5 s per worker). worker-2 dies while its
siblings are still running. They finish, but the superstep is discarded and `invoke()` raises.
The checkpoint still holds their writes, so the resume runs worker-2 alone:

```
  0.16s  planner          subtasks (llm) -> landscape, risks, plan
  0.16s  worker-1         start 'landscape' (attempt 1)
  0.18s  worker-2         start 'risks' (attempt 1)
  0.18s  worker-2         CRASH worker-2: search tool backend unavailable (simulated) -> unhandled, the whole superstep aborts
  0.18s  worker-3         start 'plan' (attempt 1)
  0.67s  worker-1         done 'landscape' (416 chars)
  0.76s  worker-3         done 'plan' (391 chars)
  0.76s  runtime          graph.invoke() raised PermanentAgentError: worker-2: search tool backend unavailable (simulated)
  0.77s  runtime          checkpoint after crash: worker[worker-1]: done, writes saved; worker[worker-2]: FAILED; worker[worker-3]: done, writes saved
  0.77s  runtime          judge ran? False. next=('worker',)
  0.77s  operator         backend for worker-2 fixed -> graph.invoke(None, same thread) to resume
  0.77s  worker-2         start 'risks' (attempt 2)
  1.28s  worker-2         done 'risks' (412 chars)
  1.31s  judge            round 1: 3/3 usable results
  1.44s  judge            verdict: APPROVE - All subtasks passed review.

calls per agent: planner=1, worker-1=1, worker-2=2, worker-3=1, judge=1   wall time: 1.47s
```

### Real output: the judge-down scenario

The LLM judge is down for the whole run and worker-3 returns junk. Rule-based checks still catch
the junk, but they can't judge quality, so the run ends `APPROVE_UNREVIEWED`, not `APPROVE`:

```
  0.91s  judge            round 1: 3/3 usable results
  0.91s  judge            FAIL (permanent) judge: model API unavailable (simulated) -> falling back to rule-based checks; the verdict will be marked UNREVIEWED
  0.91s  judge            'plan' scored 2/10 -> Off-topic or non-answer; does not address the subtask.
  0.91s  judge            verdict: REVISE - Sending ['plan'] to the fallback worker (round 2).
  0.92s  fallback-worker  start 'plan' (attempt 1, given 2 passed section(s) as context)
  1.45s  fallback-worker  done 'plan' (496 chars)
  1.45s  judge            round 2: 3/3 usable results
  1.45s  judge            FAIL (permanent) judge: model API unavailable (simulated) -> falling back to rule-based checks; the verdict will be marked UNREVIEWED
  1.45s  judge            verdict: APPROVE_UNREVIEWED - All subtasks passed automatic checks, but the LLM judge was down: quality was NOT reviewed.
```

### Real output: the hung scenario

`python -m pipeline --scenario hung`. Workers 1 and 2 are done at 1.2 s. Without a deadline they
would wait for worker-3 forever; with one, each attempt is abandoned after 2 s:

```
  0.59s  worker-1         start 'landscape' (attempt 1)
  0.59s  worker-2         start 'risks' (attempt 1)
  0.61s  worker-3         start 'plan' (attempt 1)
  1.19s  worker-1         done 'landscape' (416 chars)
  1.20s  worker-2         done 'risks' (412 chars)
  2.67s  worker-3         FAIL (transient) worker-3: no answer after 2s, call abandoned -> raising so RetryPolicy retries this node only
  2.72s  worker-3         start 'plan' (attempt 2)
  4.85s  worker-3         FAIL (transient) worker-3: no answer after 2s, call abandoned -> retries exhausted after 2 attempt(s) (timeouts get fewer), falling back
  4.86s  judge            round 1: 2/3 usable results; failed: ['plan']
  5.10s  judge            verdict: REVISE - Sending ['plan'] to the fallback worker (round 2).
  5.16s  fallback-worker  start 'plan' (attempt 1, given 2 passed section(s) as context)
  5.82s  fallback-worker  done 'plan' (496 chars)
  6.03s  judge            verdict: APPROVE - All subtasks passed review.
```

Note the price of retrying a hang: a deadline is per attempt, so the worst case is attempts x
deadline. That's why timeouts get their own, smaller limit (`Resilience.timeout_attempts`, 2)
than errors (`max_attempts`, 3): an error is often a blip, but a backend that hung once usually
hangs again. One retry covers a one-off network stall; after that the fallback worker takes
over. LangGraph takes a list of `RetryPolicy`, and the first whose `retry_on` matches wins, so
the timeout policy goes first:

```python
retry = [
    RetryPolicy(max_attempts=res.timeout_attempts, retry_on=AgentTimeoutError, **common),
    RetryPolicy(max_attempts=res.max_attempts, retry_on=TransientAgentError, **common),
]
```

### Real output: the human scenario

`python -m pipeline --scenario human`. Two workers are down and the fallback fails its first
try, so after round 2 the judge says REJECT. With `Resilience(human_review=True)` the run doesn't
end there: it pauses, and the person's answer decides what happens next.

```
  1.41s  judge            round 2: 1/3 usable results; failed: ['landscape', 'risks']
  1.58s  judge            verdict: REJECT - Only 1/3 usable results; below the minimum of 2.
  1.64s  runtime          PAUSED, waiting for a person: The judge says REJECT: Only 1/3 usable results; below the minimum of 2. What should happen?
  1.66s  human            answers 'retry' -> graph.invoke(Command(resume='retry'), same thread)
  1.73s  human            RETRY -> sending ['landscape', 'risks'] to the fallback worker (round 3)
  1.78s  fallback-worker  start 'landscape' (attempt 2, given 1 passed section(s) as context)
  1.78s  fallback-worker  start 'risks' (attempt 2, given 1 passed section(s) as context)
  2.32s  fallback-worker  done 'landscape' (499 chars)
  2.35s  judge            round 3: 3/3 usable results
  2.53s  judge            verdict: APPROVE - All subtasks passed review.
```

With `--human accept` the run ships the one good section as `APPROVE_DEGRADED`, and the
verdict says a person accepted the gaps; with `--human cancel` it ends `REJECT`, again saying
who decided (`decided_by: "human"` in the verdict). An answer that isn't one of the three is
asked again, never guessed. With no answer at all the run simply stays paused in the
checkpoint: anyone can resume it later with `graph.invoke(Command(resume="accept"), config)`.

### Real output: resume after a restart

With the in-memory checkpointer, a crashed or paused run only survives as long as the process.
`--db` keeps checkpoints in a SQLite file instead, so the run outlives the process. The first
process stops at the crash and prints how to resume; a second process, which shares nothing
with the first but the file, finishes it:

```
$ python -m pipeline --scenario crash --db runs.sqlite
  ...
  1.43s  runtime          checkpoint after crash: worker[worker-1]: done, writes saved; worker[worker-2]: FAILED; worker[worker-3]: done, writes saved
calls per agent: planner=1, worker-1=1, worker-2=1, worker-3=1
saved in runs.sqlite, stopped by the crash. Resume it from any new process with:
  python -m pipeline --db runs.sqlite --resume crash-98b7bf25

$ python -m pipeline --db runs.sqlite --resume crash-98b7bf25
  0.00s  runtime          loaded from the checkpoint: worker[worker-1]: done, writes saved; worker[worker-2]: FAILED; worker[worker-3]: done, writes saved
  0.00s  runtime          next=('worker',) -> graph.invoke(None, same thread) re-runs only what didn't finish
  0.03s  worker-2         start 'risks' (attempt 1)
  0.56s  worker-2         done 'risks' (412 chars)
  0.62s  judge            round 1: 3/3 usable results
  0.79s  judge            verdict: APPROVE - All subtasks passed review.
calls per agent: worker-2=1, judge=1
```

The second process ran worker-2 and the judge, nothing else: the planner's plan and the work of
workers 1 and 3 came out of the file. A pause works the same way. `--scenario human --db
runs.sqlite` leaves the run waiting for a person; days later,
`--db runs.sqlite --resume human-<id> --human retry` answers it, and only the fallback worker and
the judge run. Resuming a finished run does nothing. A resumed run starts with every simulated
backend fixed, as if the operator repaired it before restarting.

### Real output: the breaker scenario

`python -m pipeline --scenario breaker` runs one graph five times in a row, as a service would.
Each run is its own thread; the circuit breaker is the only thing they share. Time between runs
is a simulated clock, so the 30 s cooldown passes without waiting:

```
  0.00s  runtime          === run 1/5 (thread breaker-a1c669c4) ===
  0.81s  worker-2         FAIL (transient) worker-2: HTTP 429 rate limited (simulated, attempt 3) -> retries exhausted after 3 attempt(s), falling back
  2.21s  runtime          === run 2/5 (thread breaker-c2424a2c) ===
  3.06s  worker-2         FAIL (transient) worker-2: HTTP 429 rate limited (simulated, attempt 3) -> retries exhausted after 3 attempt(s), falling back
  3.06s  worker-2         breaker OPENS for worker-2: calls skipped for the next 30s
  4.38s  runtime          === run 3/5 (thread breaker-ce86b56e) ===
  4.86s  worker-2         breaker OPEN: worker-2's backend failed 2 runs in a row; call skipped, next probe in 29s -> failure record, no retries
  5.65s  fallback-worker  start 'risks' (attempt 1, given 2 passed section(s) as context)
  ...
  8.44s  operator         30s later (simulated clock)
  8.44s  operator         the backend is back up
  8.44s  runtime          === run 5/5 (thread breaker-635fbc94) ===
  8.93s  worker-2         start 'risks' (attempt 1, breaker probe: one try, no retries)
  9.44s  worker-2         breaker CLOSED: the probe worked, worker-2's backend is back
  9.76s  judge            verdict: APPROVE - All subtasks passed review.
calls per agent: planner=5, worker-1=5, worker-2=7, worker-3=5, fallback-worker=4, judge=9
  run 1: planner=1, worker-1=1, worker-2=3, worker-3=1, fallback-worker=1, judge=2
  run 2: planner=1, worker-1=1, worker-2=3, worker-3=1, fallback-worker=1, judge=2
  run 3: planner=1, worker-1=1, worker-3=1, fallback-worker=1, judge=2
  run 4: planner=1, worker-1=1, worker-3=1, fallback-worker=1, judge=2
  run 5: planner=1, worker-1=1, worker-2=1, worker-3=1, judge=1
```

worker-2 made 7 calls instead of 13 (3 per failed run, then 1). That's the whole saving: the
breaker stops the calls to the dead backend and their waits, here three attempts with backoff
or, with a deadline, up to two 90 s timeouts per run. It doesn't save the judge's round: an
open breaker still hands back a failed section, which the judge sends to the fallback worker,
so runs 3-4 cost the same two judge rounds as runs 1-2.

The breaker counts outcomes, not attempts: a run whose retries all failed is one failure, and
any answer resets the count, even a bad one (bad output is the judge's job, not an outage).
The probe gets one try and no retries, so checking a backend that is still down costs a single
call. The state lives in this process's memory; several processes would need a shared store
(Redis, a database row) to agree on it.

### Real output: summary of all fifteen

```
scenario           crashed?        final verdict       calls per agent
happy              no              approve             planner=1, worker-1=1, worker-2=1, worker-3=1, judge=1
transient          no              approve             planner=1, worker-1=1, worker-2=3, worker-3=1, judge=1
crash              yes -> resumed  approve             planner=1, worker-1=1, worker-2=2, worker-3=1, judge=1
recover            no              approve             planner=1, worker-1=1, worker-2=1, worker-3=1, fallback-worker=1, judge=2
bad_output         no              approve             planner=1, worker-1=1, worker-2=1, worker-3=1, fallback-worker=1, judge=2
degraded           no              approve_degraded    planner=1, worker-1=1, worker-2=1, worker-3=1, fallback-worker=1, judge=2
reject             no              reject              planner=1, worker-1=1, worker-2=1, worker-3=1, fallback-worker=2, judge=2
retries_exhausted  no              approve             planner=1, worker-1=1, worker-2=3, worker-3=1, fallback-worker=1, judge=2
planner_down       no              approve             planner=1, worker-1=1, worker-2=1, worker-3=1, judge=1
judge_down         no              approve_unreviewed  planner=1, worker-1=1, worker-2=1, worker-3=1, fallback-worker=1, judge=2
inconsistent       no              approve             planner=1, worker-1=1, worker-2=1, worker-3=1, fallback-worker=1, judge=2
hung               no              approve             planner=1, worker-1=1, worker-2=1, worker-3=2, fallback-worker=1, judge=2
human              paused -> retry  approve             planner=1, worker-1=1, worker-2=1, worker-3=1, fallback-worker=4, judge=3
breaker            no              approve             planner=5, worker-1=5, worker-2=7, worker-3=5, fallback-worker=4, judge=9
flawed             no              approve (notes on 1 section)  planner=1, worker-1=1, worker-2=1, worker-3=1, judge=1
```

The call counts are the proof: retries and resumes touch only the agent that failed. In `crash`,
the resume re-ran worker-2 and nothing else, not even the planner.

### Real output: Claude (`claude-opus-5-5`) on the recover scenario

`python -m pipeline --llm claude --scenario recover`. Every agent is a real model call; only
worker-2's failure is injected. Claude wrote its own plan, and the fallback worker's section
scraped through the judge's bar at 6/10:

```
  0.22s  planner          planning task: 'Adopt AI agents in a 50-person logistics company'
 12.88s  planner          subtasks -> use_case_assessment, technology_vendor_plan, people_change_rollout
 12.89s  worker-1         start 'use_case_assessment' (attempt 1)
 12.91s  worker-2         start 'technology_vendor_plan' (attempt 1)
 12.91s  worker-2         FAIL (permanent) worker-2: search tool backend unavailable (simulated) -> isolated, returning a failure record
 12.91s  worker-3         start 'people_change_rollout' (attempt 1)
 20.11s  worker-1         done 'use_case_assessment' (1499 chars)
 21.43s  worker-3         done 'people_change_rollout' (1963 chars)
 21.44s  judge            round 1: 2/3 usable results; failed: ['technology_vendor_plan']
 36.19s  judge            verdict: REVISE - Sending ['technology_vendor_plan'] to the fallback worker (round 2).
 36.20s  fallback-worker  start 'technology_vendor_plan' (attempt 1)
 43.12s  fallback-worker  done 'technology_vendor_plan' (1378 chars)
 43.12s  judge            round 2: 3/3 usable results
 58.49s  judge            verdict: APPROVE - All subtasks passed review.

calls per agent: fallback-worker=1, worker-1=1, worker-2=1, worker-3=1   wall time: 58.50s
final verdict: APPROVE after 2 judge round(s); scores={'use_case_assessment': 7, 'technology_vendor_plan': 6, 'people_change_rollout': 7}
```

### Real output: Claude on the first seven scenarios

`python -m pipeline --llm claude` produced the same verdicts as the stub. The difference is that
the judge is now a real reviewer. (This run predates scenarios 8-10, so its call counts don't yet
include the planner and judge. Scenarios 8-10 on Claude are in the next section.)

```
scenario    crashed?        final verdict     calls per agent                                         time
happy       no              approve           fallback-worker=1, worker-1=1, worker-2=1, worker-3=1   69.31s
transient   no              approve           worker-1=1, worker-2=3, worker-3=1                      34.85s
crash       yes -> resumed  approve           worker-1=1, worker-2=2, worker-3=1                      47.26s
recover     no              approve           fallback-worker=1, worker-1=1, worker-2=1, worker-3=1   55.26s
bad_output  no              approve           fallback-worker=1, worker-1=1, worker-2=1, worker-3=1   57.74s
degraded    no              approve_degraded  fallback-worker=1, worker-1=1, worker-2=1, worker-3=1   47.89s
reject      no              reject            fallback-worker=2, worker-1=1, worker-2=1, worker-3=1   41.48s
```

**The happy path found a failure nobody injected.** No fault was configured, yet the
`fallback-worker` ran. Claude's judge rejected worker-3's genuine output:

```
 25.57s  judge            round 1: 3/3 usable results
 41.14s  judge            'change_mgmt_rollout' scored 5/10 -> The roadmap uses unfilled placeholders
                          ([Use Case A/B], [Tool X]) instead of the use cases and tools already chosen ...
                          KPIs are not aligned with the pilot KPIs in the use-case section.
 41.15s  judge            verdict: REVISE - Sending ['change_mgmt_rollout'] to the fallback worker (round 2).
 50.29s  fallback-worker  done 'change_mgmt_rollout' (1836 chars)
 69.31s  judge            verdict: APPROVE - All subtasks passed review.
```

That is scenario 5 (silent bad output) happening for real. The workers can't see each other's
output while they run in parallel, so one of them wrote a generic template. Nothing raised; only
the judge caught it. Scenario 11 (`inconsistent`) now reproduces it on purpose, and the pipeline
has a fix for it (next section). In `bad_output`, the judge scored the injected junk 0/10 ("a refusal plus
lorem ipsum placeholder text").

### Real output: Claude on scenario 11, the consistency fix

Two changes target the root cause, which is that parallel workers can't see each other:

- The **judge scores the sections against each other**, not one by one. A section that ignores,
  contradicts or duplicates another one's choices, or leaves `[Tool X]`-style placeholders,
  loses points, and the judge names what it ignored.
- The **fallback worker gets the sections that passed as context**, so its redo builds on
  them instead of guessing again. (Without the LLM judge, a rule-based placeholder check covers
  the obvious cases.)

`python -m pipeline --llm claude --scenario inconsistent`. worker-3's template is injected;
everything else is Claude:

```
 19.91s  judge            round 1: 3/3 usable results
 29.15s  judge            'change_management_rollout' scored 1/10 -> This is an unfilled template with placeholders:
                          [Use Case A], [Tool X], [Use Case B/C], [KPI 1], [KPI 2]. It ignores use_case_assessment's
                          choice to run document processing and the shipment-status agent in parallel over 90 days
                          and then quote drafting. It ignores tech_vendor_security's tools (n8n, Rossum/Nanonets,
                          Copilot for 10-15 power users) and its human-approval rules. ...
 29.16s  judge            verdict: REVISE - Sending ['change_management_rollout'] to the fallback worker (round 2).
 29.16s  fallback-worker  start 'change_management_rollout' (attempt 1, given 2 passed section(s) as context)
 40.49s  fallback-worker  done 'change_management_rollout' (1776 chars)
 56.39s  judge            verdict: APPROVE - All subtasks passed review.

final verdict: APPROVE after 2 judge round(s); scores={'use_case_assessment': 8, 'tech_vendor_security': 8, 'change_management_rollout': 8}
```

The redone section is built on the other two. Its timeline runs "document processing and the
shipment-status agent in parallel" for 0-3 months, then adds quote drafting. It rolls out
"Copilot to 12 power users", and it gives the operations manager ownership of "the n8n
workflows". It scored 8/10. The redo in the unscripted happy-path run above, which had no
context, scored 7.

With the stricter judge, a fresh `happy` run on Claude still passed in one round (7 / 6 / 6).

**An outage we didn't plan.** The first attempt at this run hit a real network blip: for about
a minute every API call timed out while connecting. The pipeline did what it is built to do.
Every role retried 3 times and then fell back: a template plan, failure records, and rule-based
checks (which still flagged the placeholders). The fallback worker's 9 attempts failed too, so
the run ended `REJECT - Only 0/3 usable results`, not with a crash or a fake approval.

### Real output: what failure costs (tokens and cost per agent)

With Claude, every run also prints tokens and an estimated cost per agent (list prices from
`src/pipeline/usage.py`; your Console has the billed amount). Injected failures never reach the
model, so they cost nothing; what costs money is the recovery: the fallback worker, and the judge
reading every section again. `python -m pipeline --llm claude --scenario recover`:

```
calls per agent: planner=1, worker-1=1, worker-2=1, worker-3=1, fallback-worker=1, judge=3   wall time: 108.47s
tokens and est. cost (list prices): planner 530 in / 897 out $0.020; worker-1 326 in / 741 out $0.016;
  worker-3 314 in / 838 out $0.018; fallback-worker 2.1k in / 716 out $0.023; judge 5.3k in / 2.3k out $0.067
  total: 14.0k tokens, $0.143
```

The judge is almost half the bill: it reads all three sections every round. The fallback worker
reads more than any first-round worker (2.1k tokens in vs about 300), because it now gets the
sections that passed as context. `judge=3` is a real connection reset in round 2, retried by
`RetryPolicy`. A call that never got a response records no tokens.

The same run found a bug in the consistency check. In round 2 the stricter judge gave 5/10 to a
section it had passed in round 1, because it ignored the pilot choices and timeline of another
section. Round 2 is the last round, so the verdict said that section "could not be produced" and
the report replaced its text with `MISSING`. Now the verdict tells the two gaps apart:
`missing` (nothing was produced) and `below_bar` (produced, but failed the final review). A
below-bar section stays in the report under a `BELOW THE BAR` warning with the judge's reason.

### Real output: scenarios 1-11 on Claude, on a flaky network

`python -m pipeline --llm claude`, run before scenario 12 existed: about 110 model calls, 120k tokens,
**est. $1.31** at list prices. The network was unreliable for most of the run: connection resets,
DNS failures (`getaddrinfo failed`) and 5-second connect timeouts. That made 24 *real* failures
on top of the injected ones, in 9 of the 11 scenarios:

```
scenario           final verdict     real network errors (agent)   tokens  est. cost
happy              approve           3 (worker-3)                  13.1k   $0.133
transient          approve           1 (worker-3)                  17.7k   $0.194
crash              approve           1 (worker-3)                   8.9k   $0.108
recover            approve           3 (worker-3)                  13.1k   $0.142
bad_output         approve           4 (worker-2, fallback)        13.1k   $0.135
degraded           approve_degraded  1 (worker-3)                  10.1k   $0.111
reject             reject            0                              6.8k   $0.075
retries_exhausted  approve_degraded  3 (fallback)                  12.7k   $0.140
planner_down       approve           2 (worker-2, worker-3)         6.2k   $0.076
judge_down         approve_degraded  6 (worker-2, fallback)         4.3k   $0.054
inconsistent       approve           0                             14.0k   $0.145
```

No run crashed and none reported a section it didn't have. In `happy`, worker-3 lost its
connection 3 times; it fell back to a failure record, and the fallback worker covered it.
`retries_exhausted` and `judge_down` ended `approve_degraded` instead of their scripted
verdicts. In both, the network also took out the fallback worker, so the section really
couldn't be produced, and the verdict says so. In `crash`, the naive graph lost *two* workers
in the same superstep: the injected worker-2 and the real worker-3. The checkpoint after the
crash shows both as `FAILED`, and the resume re-ran exactly those two.

What the costs show:

- The happy path is not the cheapest run. Runs with a failure *before* the expensive part are
  cheaper: `reject` stops early, and `planner_down` skips the planning call.
- `transient` was the most expensive run ($0.19), and the scripted retries were not the reason.
  The consistency check gave worker-3's section 5/10 for putting the pilot in dispatch, which
  the use-case section had ruled out. That cost a fallback call and a second judge round.
- `judge_down` was the cheapest run ($0.05), because the LLM judge never billed. It is also the
  one run whose quality nobody reviewed. A cheap run is not a sign of a healthy one.

### Real output: Claude on scenarios 8-10

```
scenario           final verdict       scores (by subtask)   calls per agent                                                            time
retries_exhausted  approve             8 / 7 / 8             planner=1, worker-1=1, worker-2=3, worker-3=1, fallback-worker=1, judge=2  57.06s
planner_down       approve             7 / 7 / 7             planner=1, worker-1=1, worker-2=1, worker-3=1, judge=1                     24.71s
judge_down         approve_unreviewed  6 / 6 / 6             planner=1, worker-1=1, worker-2=1, worker-3=1, fallback-worker=1, judge=2  33.92s
```

Two things are only visible with a real model:

- **The template plan was good enough.** With the planner down, Claude's workers still produced
  sections the real judge scored 7/10, and the run was the fastest of all (no 14 s planning
  call). A cheap fallback doesn't have to be a bad one.
- **Rule-based scores are flat.** In `judge_down`, every section that passed the checks got
  exactly 6/10, the rules' pass score. They can tell "missing or junk" from "present", nothing
  more. That's why the verdict says `APPROVE_UNREVIEWED`:

```
 25.28s  judge            round 1: 3/3 usable results
 25.33s  judge            FAIL (permanent) judge: model API unavailable (simulated) -> falling back to rule-based checks; the verdict will be marked UNREVIEWED
 25.33s  judge            'people_and_rollout' scored 2/10 -> Off-topic or non-answer; does not address the subtask.
 25.38s  judge            verdict: REVISE - Sending ['people_and_rollout'] to the fallback worker (round 2).
 25.43s  fallback-worker  start 'people_and_rollout' (attempt 1)
 33.92s  fallback-worker  done 'people_and_rollout' (2018 chars)
 33.92s  judge            round 2: 3/3 usable results
 33.92s  judge            FAIL (permanent) judge: model API unavailable (simulated) -> falling back to rule-based checks; the verdict will be marked UNREVIEWED
 33.92s  judge            verdict: APPROVE_UNREVIEWED - All subtasks passed automatic checks, but the LLM judge was down: quality was NOT reviewed.
```

### Real output: Claude on scenarios 12-13

```
scenario  final verdict  scores (by subtask)  calls per agent                                                            cost    time
hung      approve        8 / 7 / 8            planner=1, worker-1=1, worker-2=1, worker-3=3, fallback-worker=1, judge=2  $0.136  312.34s
hung (*)  approve        8 / 6 / 6            planner=1, worker-1=1, worker-2=1, worker-3=2, fallback-worker=1, judge=2  $0.152  231.08s
human     approve        9 / 8 / 7            planner=1, worker-1=1, worker-2=1, worker-3=1, fallback-worker=4, judge=3  $0.167   68.12s
```

(*) After timeouts got their own attempt limit (`timeout_attempts=2`, see below); the first `hung`
row is from before, with 3 attempts like any error. The scores differ because each run is a new
plan and new sections from Claude, not because of the change.

**`hung`: the deadline is what lets the run finish, and on Claude it costs minutes.** A real
model call can legitimately take tens of seconds, so the deadline can't go below 90 s
(`ClaudeLLM.min_timeout`). Three abandoned attempts are 4.5 minutes of waiting before the
fallback worker gets the section. The waiting costs time but no tokens: in this scenario the hang
is simulated before the request, so worker-3 never sent one and has no line in the cost
breakdown. A real request that runs past the deadline is cut off: see "A missed deadline closes
the request" in the notes.

```
 13.43s  worker-3         start 'people_and_rollout' (attempt 1)
 21.52s  worker-1         done 'use_case_assessment' (1601 chars)
 22.96s  worker-2         done 'tech_and_vendor_plan' (1902 chars)
103.68s  worker-3         FAIL (transient) worker-3: no answer after 90s, call abandoned -> raising so RetryPolicy retries this node only
193.78s  worker-3         FAIL (transient) worker-3: no answer after 90s, call abandoned -> raising so RetryPolicy retries this node only
284.43s  worker-3         FAIL (transient) worker-3: no answer after 90s, call abandoned -> retries exhausted after 3 attempt(s), falling back
284.43s  judge            round 1: 2/3 usable results; failed: ['people_and_rollout']
293.10s  fallback-worker  start 'people_and_rollout' (attempt 1, given 2 passed section(s) as context)
312.33s  judge            verdict: APPROVE - All subtasks passed review.
```

Workers 1 and 2 were done at 23 s; the run ended at 312 s. Retrying a call that hung rarely
helps, so timeouts now get 2 attempts instead of 3. The same scenario on Claude after that change
ends at 231 s instead of 312 s, one 90 s deadline less:

```
 12.45s  worker-3         start 'change_and_rollout' (attempt 1)
102.53s  worker-3         FAIL (transient) worker-3: no answer after 90s, call abandoned -> raising so RetryPolicy retries this node only
192.72s  worker-3         FAIL (transient) worker-3: no answer after 90s, call abandoned -> retries exhausted after 2 attempt(s) (timeouts get fewer), falling back
213.57s  fallback-worker  done 'change_and_rollout' (2058 chars)
230.83s  judge            verdict: APPROVE - All subtasks passed review.
```

**`human`: the person's answer bought the best sections of the run.** After two failed rounds the
judge said REJECT and the run paused. The scripted answer `retry` sent only the two missing
sections to the fallback worker, which scored them 9 and 8, above the section that never
failed (7):

```
 43.11s  judge            verdict: REJECT - Only 1/3 usable results; below the minimum of 2.
 43.18s  runtime          PAUSED, waiting for a person: The judge says REJECT: Only 1/3 usable results; below the minimum of 2. What should happen?
 43.20s  human            answers 'retry' -> graph.invoke(Command(resume='retry'), same thread)
 43.29s  human            RETRY -> sending ['use_case_assessment', 'tech_vendor_evaluation'] to the fallback worker (round 3)
 53.76s  judge            round 3: 3/3 usable results
 68.11s  judge            verdict: APPROVE - All subtasks passed review.
```

### Real output: does the fallback worker write worse? 10 + 10 runs on Claude

One run per scenario says little: the judge varies, and Claude writes a new plan each time.
[`scripts/eval_fallback.py`](scripts/eval_fallback.py) runs `happy` and `recover` ten times
each on Claude, with **one plan reused by every run**, so the three subtasks are the same.
Then it compares section 2 written by worker-2 (`happy`) with section 2 written by the fallback
worker after worker-2 failed (`recover`). Every run is saved to
[`docs/eval/fallback.jsonl`](docs/eval/fallback.jsonl) as it finishes;
`python scripts/eval_fallback.py --summary` rebuilds the table from it.

```
plan: 1. use_case_portfolio, 2. tech_and_vendors, 3. people_and_rollout

happy: 10 runs (0 excluded: real errors)
  decisions: {'approve': 10}; judge rounds: {2: 7, 1: 3}
  section 1 by worker-1        mean 8.0, min 8, max 8, n 10  [8, 8, 8, 8, 8, 8, 8, 8, 8, 8]
  section 2 by worker-2        mean 6.8, min 6, max 7, n 10  [6, 6, 7, 7, 7, 7, 7, 7, 7, 7]
  section 3 by fallback-worker mean 8.0, min 8, max 8, n 7  [8, 8, 8, 8, 8, 8, 8]
  section 3 by worker-3        mean 6.0, min 6, max 6, n 3  [6, 6, 6]
  cost per run: mean $0.149 (total $1.49); time per run: mean 46s

recover: 10 runs (0 excluded: real errors)
  decisions: {'approve_degraded': 4, 'approve': 6}; judge rounds: {2: 10}
  section 1 by worker-1        mean 7.8, min 6, max 8, n 10  [6, 8, 8, 8, 8, 8, 8, 8, 8, 8]
  section 2 by fallback-worker mean 7.1, min 7, max 8, n 10  [7, 7, 7, 7, 7, 7, 7, 7, 7, 8]
  section 3 by fallback-worker mean 6.4, min 5, max 8, n 8  [5, 5, 5, 6, 7, 7, 8, 8]  + 1 failed (no text)
  section 3 by worker-3        mean 6.0, min 6, max 6, n 1  [6]
  cost per run: mean $0.153 (total $1.53); time per run: mean 60s

total spent on runs: $3.03 (planner call not included)
```

What it shows:

- **The fallback did not write the failed section worse.** Section 2 scored 7.1 (7-8) from the
  fallback against 6.8 (6-7) from worker-2. The fallback gets the passed sections as context,
  and that seems to make up for being second. The judge is steady enough to read a 1-point
  difference: section 1, the same worker-1 in both scenarios, got 8 in 19 of 20 runs.
- **The loss shows up in the next section over.** worker-3's section falls below the bar in
  most runs, in both scenarios, so the fallback rewrites it. In `happy` it gets that job alone,
  with two passed sections as context, and scored 8 every time (7 of 7). In `recover` it
  rewrites sections 2 and 3 in the same round, each with only section 1 as context: section 3
  scored 5-8 and stayed below the bar in 3 runs. Those 3, plus one real failure, are the 4
  `approve_degraded` in `recover` against none in `happy`. Less context and two jobs at once
  come together here, so this run can't tell which one matters.
- **The money cost is about the same.** $0.149 against $0.153 per run: both scenarios pay a
  second judge round (in `happy`, for worker-3's section), and the injected failure never
  reaches the API. `recover` takes 14 s longer per run.
- **One failure was real.** The network on this machine was unstable during the run: in
  `recover` #8 the fallback worker's calls to rewrite section 3 failed 4 times in a row. It
  is counted apart ("1 failed"), not as a 0 score, and the run is kept because its section 2,
  the one compared, was written and scored.

The limits: one task, one plan, one model, ten runs each, and the scores come from an LLM judge
(the same model), in whole points. It says how this pipeline behaves on this task, not how
good the text is. The script gives the planner and the judge 30 s to open a connection (the
SDK's default is 5 s) because of that network; it changes nothing else.

### Real output: why worker-3 kept failing review, and the fix

In the runs above the judge sent worker-3's section back most of the time, with nothing broken.
Four more `happy` runs on the same plan, this time saving the judge's notes, showed why: in all
three rejections the first complaint was that the section said "the pilot use case" and "the
selected platform" instead of naming them. worker-3 was following orders. The planner had been
asked for *independent* subtasks, so it told worker-3 "do not choose specific technologies or
specific use cases; refer to them generically", and the judge rejects placeholders and sections
that ignore the others' choices. Of 4 new plans from that planner prompt, 3 told a section to
stay generic about something another section decides.

The fix is in the planner's prompt, not the judge's: when a subtask depends on a choice another
one makes, the planner makes that choice and writes it into every subtask that needs it.

| `happy` on Claude | before (14 runs, one plan) | after (4 runs, a new plan each) |
|---|---|---|
| worker-3's section passes the first review | 4 of 14 | 4 of 4 |
| runs that end in one judge round | 4 of 14 | 3 of 4 |
| cost per run | $0.150, without the planner call | $0.173, with it |

- **It did not make runs cheaper.** Fewer second rounds should save money, but the runs after
  the fix cost no less. Part of the gap is the planner call, which only the second column pays.
- **The one rejection left is a different kind.** In run 1 worker-2 used an escalation threshold
  and a pilot cost that didn't match section 1: a shared number the planner had not fixed.
- **It is a small sample.** The 14 runs before share one plan, so they describe that plan more
  than the pipeline, and 4 runs after is few.
- **A first attempt at the 4 runs is not counted.** The network failed and only 1 of the 12
  original sections reached the judge. It is kept in `docs/eval/planner_after_network_failures.jsonl`.

This also suggested why section 3 did worse in `recover`: the fallback rewrote it without
section 2, so it couldn't name the platform. v1.1 below follows that lead. Every other Claude
output in this README predates the new planner prompt.

### v1.1: redos run one at a time

When the judge sends two sections back in the same round, the fallback worker used to rewrite
them side by side. Each redo got the sections that had passed, but not the other redo, so two
rewrites could make choices that clash. In `recover` that was the common case before the
planner fix (9 of 10 runs, above), and section 3 stayed below the bar in 3 of them.

Now the redos run one after another, in plan order, and each one also gets the sections already
redone in that round. The judge runs once, after the last one. A test checks it on the stub:
with worker-2 down and worker-3 writing junk, the redo of section 3 gets section 2's new text.

**This fix is not measured on Claude.** Four `recover` runs with the new planner prompt
(`docs/eval/recover_before.jsonl`, $0.184 per run) showed the case has become rare:

- In runs 1-3 worker-3 passed the first review, so the fallback rewrote section 2 alone.
- Only run 4 rewrote two sections, and not because of the judge: worker-3's call timed out
  on a bad network. The fallback's redo of section 3 failed too (the script didn't save why),
  so the run shipped without it.

To measure the fix you would have to force two failures at once, which `recover` no longer
does by itself. It matters in the cases that do: two workers down, or a bad network.

**An open question.** In run 1 the judge passed section 3 in round 1 and scored it 5 in round
2, for an arithmetic error in its payback figures. The section had not changed, and there was no
round left to fix it, so the run ended `approve_degraded`. One case is not a pattern, but it
suggests the judge's second look, not the fallback, is now where `recover` loses quality.

### Does the judge change its mind about the same text?

There are two ways to explain that drop: the judge's own noise, or section 2, which the judge
sees only in round 2. [`scripts/eval_judge.py`](scripts/eval_judge.py) separates them. It writes
three sets of texts once, one per plan, then has Claude score the same texts without section 2
(as in round 1) and with it (as in round 2), twice each (`docs/eval/judge.jsonl`, $0.90):

| texts | section | without section 2 | with section 2 |
|---|---|---|---|
| set 1 | 1 | 8, 8 | 8, 8 |
| set 1 | 3 | 7, 7 | 7, 7 |
| set 2 | 1 | 7, 7 | 7, 7 |
| set 2 | 3 | 6, 6 | **5**, 6 |
| set 3 | 1 | 7, 8 | 8, 9 |
| set 3 | 3 | 7, 7 | 8, 8 |

- **The noise is small, but the bar is sharp.** The same input never moved by more than one
  point. That only matters next to the pass mark: the one section that sat at 6 dropped to 5
  once. All four reviews of it named the same main faults (an unfilled `[number]` and a go/no-go
  date that contradicts section 1); what changed was whether they were worth a 5 or a 6.
- **Seeing section 2 did not lower scores in general.** The averages moved by 0, 0, 0, -0.5, +1
  and +1.
- **Limits:** two reviews per case, three sets of texts, one task and one model. It shows that a
  borderline section can flip, not how often. It also can't say which cause was behind run 1: that
  run didn't save the round 1 score.

The pipeline is unchanged. Making a pass permanent would hide the flip, but the faults were real
every time, so it would also hide those. A 6 is better read as "check this" than as "approved".

### v1.2: what the judge finds in sections it approves

The same reviews show a bigger gap. The 12 reviews gave 29 passing scores, and **all 29 came with
written criticism**. The pipeline threw it away: the notes were printed only for sections below
the bar, so the reader of an approved report saw "All subtasks passed review" and a 7. Some of
those notes change the conclusion:

| what the approved section says | what the judge wrote about it | score |
|---|---|---|
| payback in 7.6 months | ignores about EUR 2,500 a month of running cost the section lists itself: roughly 11 months | 7, in all four reviews |
| payback in under 2 years | ignores about $13.2k a year of licenses and usage: closer to 3 years | 7, in both reviews |

Since v1.2 every final report prints the judge's notes on approved sections, above the text they
refer to, and the verdict line names those sections. `python -m pipeline --scenario flawed --report`
(offline stub, shortened):

```
Verdict: APPROVE - All subtasks passed review. The judge left notes on sections that passed: ['plan']. Read them in the report.

## Action plan  (by worker-3, score 7/10)
> PASSED WITH NOTES, not fixed: The payback ignores the EUR 2,500 a month running cost that the section itself lists.
On a net saving of EUR 5,375 a month, payback is about 11 months, not 7.6.

Action plan: build the invoice-matching agent [...] It costs EUR 60,000 to build and about EUR 2,500 a month to run.
It saves EUR 7,875 a month in handling time, so it pays back in 7.6 months.
```

- **The decision is still `approve`.** With notes on 29 of 29 passes, a separate "approved with
  notes" decision would replace `approve` in practice and tell you nothing. The text of the notes
  is what helps, so that is what the reader gets. In code, `verdict["flagged"]` lists the sections.
- **It shows the errors, it doesn't fix them.** The section still says 7.6 months. A last
  correction round could use the notes, but it could also add new mistakes, so it needs measuring.
- **Limits:** the 29 passes are repeated reviews of nine texts, on one task and one model. The
  stub's note in `flawed` is scripted, since a stub can't check arithmetic; the evidence is
  `docs/eval/judge.jsonl`. v1.2 itself has not been run on Claude.
- **With the judge down there are no notes.** The rule-based checks can't see a wrong figure, so
  the same text ends `approve_unreviewed` with nothing written next to it.

## What to take away

1. **Parallel branches share a fate by default.** LangGraph supersteps are transactional: if one
   branch raises, *none* of that superstep's updates are applied and the run stops. One bad worker
   takes the other two down with it (scenario 3).
2. **Classify failures, because each class needs a different fix.**
   - *Transient* (429, timeout, 5xx): retry the node. `RetryPolicy` retries only the failing
     branch. Pass `retry_on` explicitly: the default skips `RuntimeError`, `ValueError`, `OSError`
     and friends, so a custom error class is the reliable switch.
   - *Permanent* (auth, tool down, refusal): retrying is wasted time. Catch it in the node and
     return a **failure record** so the rest of the graph keeps going (scenario 4).
   - *Silent* (bad output): nothing raises, so retries and try/except are blind. Only a
     downstream validator or judge catches it (scenario 5).
3. **A checkpointer turns a crash into a pause.** Writes of the branches that finished are stored
   as pending writes. Fix the cause, call `graph.invoke(None, config)` on the same `thread_id`,
   and only the failed branch re-runs (scenario 3 proves it with call counts). With a durable
   checkpointer (`SqliteSaver` here, Postgres in production) that holds across a process
   restart too: the run, not the process, is the unit that survives.
4. **The judge checks against the plan, not against what came back.** A missing result is a
   failure even if no error was recorded. When recovery is exhausted the judge either ships a
   clearly labelled partial answer or rejects, instead of pretending the output is complete
   (scenarios 6 and 7).
5. **Every role needs a fallback, not just the workers.** The planner and judge are single points
   of failure: one feeds everyone, the other gates everything. The planner falls back to a
   template plan (scenario 9). The judge falls back to rule-based checks and *says so* in the
   verdict (`approve_unreviewed`, scenario 10). A fallback that hides itself is worse than a
   crash, because nobody downstream knows the quality bar was skipped.
6. **Cap retries, then fall back.** `RetryPolicy` re-raises after its last attempt, which turns a
   long rate-limit outage into a crash. Each node knows its attempt number and turns the final
   transient failure into the same fallback a permanent error gets (scenario 8).
7. **Parallel agents need a consistency check.** Workers that run in parallel can't see each
   other, so each section can be fine on its own and still not fit the others. Review the
   sections against each other, and give any redo the sections that passed (scenario 11).
   When several sections need a redo, run them one at a time so each sees the ones before it.
8. **Give every call a deadline.** A hung agent is the quiet killer: it raises nothing, so
   retries and error handling never fire, and the judge can't start until every parallel branch
   is done. A per-call deadline (`Resilience.worker_timeout`) turns the hang into a timeout that
   the existing retry-then-fall-back rule handles. Budget for attempts x deadline (scenario 12),
   and give timeouts fewer attempts than errors: a hang rarely clears on retry.
9. **Let a person make the business call.** Whether to ship a partial answer, or nothing, is not
   the model's decision. `interrupt()` pauses the run in the checkpoint, so it costs nothing
   while it waits and survives for as long as the checkpoint does; `Command(resume=...)` on the
   same thread continues it, and a "retry" re-runs only the gaps. The verdict records who
   decided, so a human override is never mistaken for the judge's verdict (scenario 13).
10. **Remember failures across runs.** Retries fix one call; they make every new run pay again
    for a backend that is down. A circuit breaker opens after a few failed runs in a row, sends
    work straight to the fallback, and lets a single probe check the backend after a cooldown
    (scenario 14).
11. **Measure the fallback before you trust it, or fear it.** Over 10 + 10 runs on Claude the
    fallback wrote the failed section as well as the original worker (7.1 against 6.8). The
    cost showed up elsewhere: rewriting two sections in one round, with less context, left one
    below the bar in 3 of 10 runs. One run per scenario would have shown neither.
12. **Make shared decisions in the plan.** Parallel workers can't see each other, so a choice
    that two of them need has to be made before they start. Telling them to stay generic only
    moves the conflict to the judge.
13. **A pass is not a clean bill of health.** A quality gate boils a review down to pass or fail,
    and the reasons are easy to lose on the way. If the judge wrote something down, show it to
    the reader, above all when the answer was approved (scenario 15).

## Layout

```
src/pipeline/
  state.py      graph state, Pydantic schemas, results reducer keyed by subtask id
  faults.py     failure taxonomy + thread-safe fault injector (also counts calls per agent)
  breaker.py    circuit breaker shared across runs (closed / open / half-open), injectable clock
  llm.py        StubLLM (offline), ClaudeLLM (Anthropic SDK, structured outputs), and the
                model-free fallbacks: template_plan, rule_based_review
  agents.py     planner, worker, judge, routing; one retry-then-fall-back rule; Resilience switches
  graph.py      StateGraph wiring, Send fan-out, RetryPolicy on every node, InMemorySaver or SqliteSaver
  scenarios.py  the fifteen scenarios and the runner (crash -> resume, pause -> answer, runs in a row)
  studio.py     one graph per scenario for LangGraph Studio / `langgraph dev`
  trace.py      timestamped event log
  usage.py      tokens and estimated cost per agent (list prices, fallback attempts priced per model)
  __main__.py   CLI
tests/test_scenarios.py
langgraph.json  registers the Studio graphs
scripts/make_gif.py  redraws docs/demo.gif from a real run (needs Pillow: pip install -e .[gif])
scripts/eval_fallback.py  repeats happy and recover on one fixed plan; results in docs/eval/
scripts/eval_judge.py     has the judge score the same texts repeatedly; results in docs/eval/
```

## Notes

- Retries live in one place on purpose: the Claude backend sets the SDK's `max_retries=0` so
  that LangGraph's `RetryPolicy` is the only retry layer and you can see each attempt. In
  production you might keep a small SDK retry budget as well.
- The naive graph (`Resilience(retry=False, isolate=False, recover=False)`) is kept on purpose for
  scenario 3. With it, a planner or judge failure crashes the run too; the tests cover both.
- With Claude, each scenario takes roughly 30-90 s and a handful of model calls; the judge is the
  slowest step. With the stub, the first thirteen run in about 22 s; `breaker` runs five times
  in a row and adds about 10 s; `flawed` adds about 1 s.
- **A missed deadline closes the request.** The worker's deadline is also passed to the backend,
  and `ClaudeLLM` makes it the SDK's request timeout (`client.with_options(timeout=...)`). When
  it passes, the SDK closes the HTTP connection itself and raises `APITimeoutError`, mapped to
  `AgentTimeoutError` so it gets the timeout retry limit. The graph's own deadline thread waits
  5 s longer (`ClaudeLLM.timeout_grace`) as a backstop: Python can't kill a thread, so that path
  can only *abandon* a call, which is what the simulated hang uses. Two tests point the real SDK
  at a local server that never answers and check that it sees the client hang up at the
  deadline, and that no thread is left behind. On Claude, one worker call with a 3 s deadline:

  ```
  deadline=3.0: AgentTimeoutError after 5.3s: no response within the deadline, request closed (APITimeoutError)
  deadline=None: answered in 11.6s (1888 chars)
  threads alive: []
  ```

  It took 5.3 s, not 3: the SDK's timeout applies to each phase (connect, send, each wait for
  data), not to the whole request, so a slow TLS handshake adds to it. The backstop bounds the
  total at deadline + 5 s. With Claude the 2 s demo deadline is raised to 90 s
  (`ClaudeLLM.min_timeout`), since a real worker call takes 10-25 s.
- What a cut request costs isn't documented: closing the connection stops this process from
  waiting, but the API docs don't say whether generation, and billing, stop on the server too.
  A cut request returns no usage, so the cost meter records nothing for it and the README's cost
  lines may under-count; the Console has the billed amount.
- On Windows, clone to a short path (e.g. `C:\code\...`). Deep folders can exceed the 260-char
  path limit when pip unpacks native packages.
- Tested with: Python 3.12 / 3.13, langgraph 1.2.25, langgraph-checkpoint 4.3.2,
  langgraph-checkpoint-sqlite 3.2.0, anthropic 2.17.0.
