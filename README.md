# LangGraph multi-agent pipeline: what happens when one agent fails?

A **planner** splits a task into three subtasks, **three workers** run them **in parallel**, and a
**judge** reviews the output. The point of the repo is not the happy path. It runs sixteen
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
 Optional, off by default: judge -> [corrector] -> END, for approved sections with a low score.
```

The compiled graph, as LangGraph draws it (`graph.get_graph().draw_mermaid()`). Dashed edges
are conditional: `planner -.-> worker` is the `Send` fan-out, `judge -.-> fallback_worker` is the
recovery round, `human_review` is the pause for a person (scenario 13), and `corrector` is the
optional last pass over approved sections (scenario 16, off by default).

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	planner(planner)
	worker(worker)
	fallback_worker(fallback_worker)
	judge(judge)
	human_review(human_review)
	corrector(corrector)
	__end__([<p>__end__</p>]):::last
	__start__ --> planner;
	corrector -.-> __end__;
	fallback_worker -.-> judge;
	human_review -.-> __end__;
	human_review -.-> corrector;
	human_review -.-> fallback_worker;
	judge -.-> __end__;
	judge -.-> corrector;
	judge -.-> fallback_worker;
	judge -.-> human_review;
	planner -.-> worker;
	worker --> judge;
	corrector -.-> corrector;
	fallback_worker -.-> fallback_worker;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

python -m pipeline                          # all 16 scenarios, offline stub LLM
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

To watch the runs step by step in LangGraph Studio, see [docs/studio.md](docs/studio.md).

## The sixteen scenarios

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
| 16 | `corrected` | same as 15 | the graph loops through a `corrector` node, one section at a time | the corrector rewrites approved sections that scored below 8, using the judge's notes; the report says nobody reviewed the new text, and if the corrector fails the approved text stays | approve, with notes, 1 corrected |

## What it looks like: the crash scenario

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

The other outputs (judge down, hung worker, pause for a person, resume after a restart, circuit
breaker, summary of all sixteen) are in [docs/scenarios.md](docs/scenarios.md).

## What the runs on Claude showed

The full numbers, tables and limits are in [docs/measurements.md](docs/measurements.md). Small
samples, one model, one task (four for the corrector), and the judge is also Claude:

- **The fallback writes as well as the original worker:** 7.1 against 6.8 out of 10, over 10 + 10
  runs. The loss showed up elsewhere: rewriting two sections in one round left one below the bar
  in 3 of 10 runs.
- **A planning problem looked like a worker problem.** worker-3 kept failing review because the
  planner told it to stay generic. With shared decisions made in the plan, its section passed the
  first review in 4 of 4 runs, against 4 of 14 before.
- **The judge is steady, but the bar is sharp.** The same input never moved by more than one point,
  which is enough to turn a 6 into a 5.
- **The judge finds errors in sections it approves.** All 29 passing scores came with written
  criticism, and the report used to drop it. Since v1.2 the reader sees it (scenario 15).
- **A last correction fixes most of those errors, at a price:** 10 or 11 of the 14 major ones in
  the first test, and all 14 that one check found in full runs on three new tasks. The corrected sections grew by more
  than 60%, a run costs $0.14 more on top of $0.17, and small contradictions between sections
  remain. That is why the corrector (v1.3, scenario 16) is off by default: turn it on with
  `--correct-below 8`.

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
14. **An improvement must not put a good answer at risk.** The corrector works on text that already
    passed, so any failure there keeps the approved text, and a rewrite that nobody reviewed is
    labelled as such (scenario 16).

## Layout

```
src/pipeline/
  state.py      graph state, Pydantic schemas, results reducer keyed by subtask id
  faults.py     failure taxonomy + thread-safe fault injector (also counts calls per agent)
  breaker.py    circuit breaker shared across runs (closed / open / half-open), injectable clock
  llm.py        StubLLM (offline), ClaudeLLM (Anthropic SDK, structured outputs), and the
                model-free fallbacks: template_plan, rule_based_review
  agents.py     planner, worker, judge, corrector, routing; one retry-then-fall-back rule; Resilience switches
  graph.py      StateGraph wiring, Send fan-out, RetryPolicy on every node, InMemorySaver or SqliteSaver
  scenarios.py  the sixteen scenarios and the runner (crash -> resume, pause -> answer, runs in a row)
  studio.py     one graph per scenario for LangGraph Studio / `langgraph dev`
  trace.py      timestamped event log
  usage.py      tokens and estimated cost per agent (list prices, fallback attempts priced per model)
  __main__.py   CLI
docs/scenarios.md     real output of the scenarios on the offline stub
docs/measurements.md  runs on Claude: scores, cost, and what changed because of them
docs/studio.md        how to watch the graphs in LangGraph Studio
tests/test_scenarios.py
langgraph.json  registers the Studio graphs
scripts/make_gif.py  redraws docs/demo.gif from a real run (needs Pillow: pip install -e .[gif])
scripts/eval_fallback.py  repeats happy and recover on one fixed plan; results in docs/eval/
scripts/eval_judge.py     has the judge score the same texts repeatedly; results in docs/eval/
scripts/eval_correct.py   has a worker fix what the judge criticised; results in docs/eval/
scripts/eval_corrector.py runs the whole graph with the corrector on three new tasks; results in docs/eval/
```

## Notes

- Retries live in one place on purpose: the Claude backend sets the SDK's `max_retries=0` so
  that LangGraph's `RetryPolicy` is the only retry layer and you can see each attempt. In
  production you might keep a small SDK retry budget as well.
- The naive graph (`Resilience(retry=False, isolate=False, recover=False)`) is kept on purpose for
  scenario 3. With it, a planner or judge failure crashes the run too; the tests cover both.
- With Claude, each scenario takes roughly 30-90 s and a handful of model calls; the judge is the
  slowest step. With the stub, the first thirteen run in about 22 s; `breaker` runs five times
  in a row and adds about 10 s; `flawed` and `corrected`
  add about 1-2 s each.
- On Windows, clone to a short path (e.g. `C:\code\...`). Deep folders can exceed the 260-char
  path limit when pip unpacks native packages.
- Tested with: Python 3.12 / 3.13, langgraph 1.2.25, langgraph-checkpoint 4.3.2,
  langgraph-checkpoint-sqlite 3.2.0, anthropic 2.17.0.
