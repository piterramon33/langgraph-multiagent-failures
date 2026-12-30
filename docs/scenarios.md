# Scenario outputs

Real output of the scenarios on the offline stub (0.5 s per worker). Back to the [README](../README.md);
runs on Claude are in [measurements.md](measurements.md).

- [The judge-down scenario](#the-judge-down-scenario)
- [The hung scenario](#the-hung-scenario)
- [The human scenario](#the-human-scenario)
- [Resume after a restart](#resume-after-a-restart)
- [The breaker scenario](#the-breaker-scenario)
- [The corrected scenario](#the-corrected-scenario)
- [Summary of all sixteen](#summary-of-all-sixteen)
- [Deadlines on Claude: what a cut request does](#deadlines-on-claude-what-a-cut-request-does)

## The judge-down scenario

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

## The hung scenario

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

## The human scenario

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

## Resume after a restart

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

## The breaker scenario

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

## The corrected scenario

`python -m pipeline --scenario corrected --report`: the judge approves a section with 7/10 and writes
down that its payback figure is wrong. The corrector gets the section and the notes (shortened):

```
  1.29s  judge            'plan' passed with 7/10, with notes that go to the corrector: The payback ignores the EUR 2,500 a month running cost [...]
  1.29s  judge            verdict: APPROVE - All subtasks passed review. The judge left notes on sections that passed: ['plan']. Read them in the report.
  1.34s  corrector        fixing 'plan' with the judge's notes (attempt 1)
  2.00s  corrector        done 'plan' (278 -> 320 chars), not reviewed again

Note: ['plan'] were rewritten after the review. The scores are for the earlier text; nobody reviewed the new one.

## Action plan  (by worker-3, then corrector, score 7/10)
> PASSED WITH NOTES, corrected but not reviewed again. Notes on the earlier text: The payback ignores the EUR 2,500 a month [...]

[...] It saves EUR 7,875 a month in handling time, or EUR 5,375 after the running cost, so it pays back in about 11 months.
```

The stub's fix is scripted, like the note it answers. What a real correction does is in
[measurements.md](measurements.md#would-a-last-correction-pass-fix-what-the-judge-found).

## Summary of all sixteen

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
corrected          no              approve (notes on 1 section, 1 corrected)  planner=1, worker-1=1, worker-2=1, worker-3=1, judge=1, corrector=1
```

The call counts are the proof: retries and resumes touch only the agent that failed. In `crash`,
the resume re-ran worker-2 and nothing else, not even the planner.

## Deadlines on Claude: what a cut request does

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
  A cut request returns no usage, so the cost meter records nothing for it and the cost
  lines in [measurements.md](measurements.md) may under-count; the Console has the billed amount.
