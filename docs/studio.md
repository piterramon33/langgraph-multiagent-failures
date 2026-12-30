# Watch it in LangGraph Studio

Back to the [README](../README.md).

`langgraph.json` registers each of the sixteen scenarios as its own graph, so you can watch the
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
fails and the breaker opens again). `flawed` and `corrected` were also added later
and only checked by the tests.
