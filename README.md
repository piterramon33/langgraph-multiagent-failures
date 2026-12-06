# LangGraph multi-agent pipeline: what happens when one agent fails?

A **planner** splits a task into three subtasks, **three workers** run them **in parallel**, and a
**judge** reviews the output. The point of the repo is not the happy path. It runs seven
scenarios that break one agent in different ways and shows, with timestamps and call counts,
what LangGraph does in each case and which defense fixes it.

```
            +-----------+
 START ---> |  planner  |
            +-----------+
                  | Send x3  (fan-out, same superstep = parallel)
     +------------+------------+
     v            v            v
 [worker-1]   [worker-2]   [worker-3]      RetryPolicy on transient errors
     +------------+------------+
                  v  (fan-in: judge runs once, after all branches)
            +-----------+    revise: Send(failed / low-score subtasks)
            |   judge   | ------------------------------+
            +-----------+                               v
              |  approve / approve_degraded /    [fallback_worker]
              v  reject                                 |
             END  <--------------- judge <--------------+
```

The compiled graph, as LangGraph draws it (`graph.get_graph().draw_mermaid()`). Dashed edges
are conditional: `planner -.-> worker` is the `Send` fan-out, `judge -.-> fallback_worker` is the
recovery round.

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	planner(planner)
	worker(worker)
	fallback_worker(fallback_worker)
	judge(judge)
	__end__([<p>__end__</p>]):::last
	__start__ --> planner;
	fallback_worker --> judge;
	judge -.-> __end__;
	judge -.-> fallback_worker;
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

python -m pipeline                          # all 7 scenarios, offline stub LLM
python -m pipeline --scenario crash         # just one
python -m pipeline --scenario degraded --report   # also print the final report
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

## The seven scenarios

| # | Scenario | What breaks | What LangGraph does | Defense shown | Final verdict |
|---|----------|-------------|---------------------|---------------|---------------|
| 1 | `happy` | nothing | 3 workers overlap in one superstep | - | approve |
| 2 | `transient` | worker-2 gets HTTP 429 twice | only that branch is retried | `RetryPolicy(retry_on=TransientAgentError)` | approve |
| 3 | `crash` | worker-2's tool is down, nothing catches it | **whole superstep aborts, `invoke()` raises, judge never runs** | checkpointer + resume: only worker-2 re-runs | approve (after resume) |
| 4 | `recover` | same as 3, but the node catches it | run continues with a failure record | judge re-dispatches to `fallback_worker` | approve |
| 5 | `bad_output` | worker-3 returns a non-answer, nothing raises | nothing - the graph thinks it worked | judge's quality gate sends it back with feedback | approve |
| 6 | `degraded` | worker-2 **and** the fallback fail | - | judge accepts 2/3 and names the gap | approve_degraded |
| 7 | `reject` | 2 of 3 workers and the fallback fail | - | judge refuses to ship below the minimum | reject |

### Real output: the crash scenario

`python -m pipeline --scenario crash` (offline stub, 0.5 s per worker). worker-2 dies while its
siblings are still running. They finish, but the superstep is discarded and `invoke()` raises.
The checkpoint still holds their writes, so the resume runs worker-2 alone:

```
  0.48s  planner          subtasks -> landscape, risks, plan
  0.49s  worker-1         start 'landscape' (attempt 1)
  0.59s  worker-2         start 'risks' (attempt 1)
  0.59s  worker-2         CRASH worker-2: search tool backend unavailable (simulated) -> unhandled, the whole superstep aborts
  0.59s  worker-3         start 'plan' (attempt 1)
  1.04s  worker-1         done 'landscape' (416 chars)
  1.12s  worker-3         done 'plan' (391 chars)
  1.12s  runtime          graph.invoke() raised PermanentAgentError: worker-2: search tool backend unavailable (simulated)
  1.12s  runtime          checkpoint after crash: worker[worker-1]: done, writes saved; worker[worker-2]: FAILED; worker[worker-3]: done, writes saved
  1.13s  runtime          judge ran? False. next=('worker',)
  1.13s  operator         backend for worker-2 fixed -> graph.invoke(None, same thread) to resume
  1.13s  worker-2         start 'risks' (attempt 2)
  1.67s  worker-2         done 'risks' (412 chars)
  1.75s  judge            round 1: 3/3 usable results
  1.92s  judge            verdict: APPROVE - All subtasks passed review.

calls per agent: worker-1=1, worker-2=2, worker-3=1   wall time: 2.02s
```

### Real output: summary of all seven

```
scenario    crashed?        final verdict     calls per agent
happy       no              approve           worker-1=1, worker-2=1, worker-3=1
transient   no              approve           worker-1=1, worker-2=3, worker-3=1
crash       yes -> resumed  approve           worker-1=1, worker-2=2, worker-3=1
recover     no              approve           fallback-worker=1, worker-1=1, worker-2=1, worker-3=1
bad_output  no              approve           fallback-worker=1, worker-1=1, worker-2=1, worker-3=1
degraded    no              approve_degraded  fallback-worker=1, worker-1=1, worker-2=1, worker-3=1
reject      no              reject            fallback-worker=2, worker-1=1, worker-2=1, worker-3=1
```

The call counts are the proof: retries and resumes touch only the agent that failed.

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
   and only the failed branch re-runs (scenario 3 proves it with call counts).
4. **The judge checks against the plan, not against what came back.** A missing result is a
   failure even if no error was recorded. When recovery is exhausted the judge either ships a
   clearly labelled partial answer or rejects, instead of pretending the output is complete
   (scenarios 6 and 7).

## Layout

```
src/pipeline/
  state.py      graph state, Pydantic schemas, results reducer keyed by subtask id
  faults.py     failure taxonomy + thread-safe fault injector (also counts calls per agent)
  llm.py        StubLLM (offline) and ClaudeLLM (Anthropic SDK, structured outputs)
  agents.py     planner, worker, judge, routing; Resilience switches
  graph.py      StateGraph wiring, Send fan-out, RetryPolicy, InMemorySaver
  scenarios.py  the seven scenarios and the runner (crash -> inspect -> fix -> resume)
  trace.py      timestamped event log
  __main__.py   CLI
tests/test_scenarios.py
```

## Notes

- Retries live in one place on purpose: the Claude backend sets the SDK's `max_retries=0` so
  that LangGraph's `RetryPolicy` is the only retry layer and you can see each attempt. In
  production you might keep a small SDK retry budget as well.
- If a transient error is still failing after `max_attempts`, `RetryPolicy` re-raises it and you
  are back in scenario 3. Combine retries with a checkpointer, or convert the final failure into
  a failure record.
- The outputs above come from the offline stub. The Claude backend has been checked for wiring
  only (request shape accepted by the SDK; a 401 maps to `PermanentAgentError`), not run end to
  end with a real key.
- Pinned and tested with: Python 3.13, langgraph 1.2.25, langgraph-checkpoint 4.3.2,
  anthropic 2.17.0.
