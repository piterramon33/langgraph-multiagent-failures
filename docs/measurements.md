# Measurements on Claude

What the pipeline did with real model calls. Back to the
[README](../README.md). Raw data is in [`eval/`](eval/).

- [Claude (`claude-opus-5-5`) on the recover scenario](#claude-claude-opus-5-5-on-the-recover-scenario)
- [Claude on the first seven scenarios](#claude-on-the-first-seven-scenarios)
- [Claude on scenario 11, the consistency fix](#claude-on-scenario-11-the-consistency-fix)
- [What failure costs (tokens and cost per agent)](#what-failure-costs-tokens-and-cost-per-agent)
- [Scenarios 1-11 on Claude, on a flaky network](#scenarios-1-11-on-claude-on-a-flaky-network)
- [Claude on scenarios 8-10](#claude-on-scenarios-8-10)
- [Claude on scenarios 12-13](#claude-on-scenarios-12-13)
- [Does the fallback worker write worse? 10 + 10 runs on Claude](#does-the-fallback-worker-write-worse-10--10-runs-on-claude)
- [Why worker-3 kept failing review, and the fix](#why-worker-3-kept-failing-review-and-the-fix)
- [v1.1: redos run one at a time](#v11-redos-run-one-at-a-time)
- [Does the judge change its mind about the same text?](#does-the-judge-change-its-mind-about-the-same-text)
- [v1.2: what the judge finds in sections it approves](#v12-what-the-judge-finds-in-sections-it-approves)
- [Would a last correction pass fix what the judge found?](#would-a-last-correction-pass-fix-what-the-judge-found)
- [v1.3: the whole pipeline on three new tasks](#v13-the-whole-pipeline-on-three-new-tasks)

## Claude (`claude-opus-5-5`) on the recover scenario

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

## Claude on the first seven scenarios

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

## Claude on scenario 11, the consistency fix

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

## What failure costs (tokens and cost per agent)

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

## Scenarios 1-11 on Claude, on a flaky network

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

## Claude on scenarios 8-10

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

## Claude on scenarios 12-13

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
the request" in [scenarios.md](scenarios.md#deadlines-on-claude-what-a-cut-request-does).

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

## Does the fallback worker write worse? 10 + 10 runs on Claude

One run per scenario says little: the judge varies, and Claude writes a new plan each time.
[`scripts/eval_fallback.py`](../scripts/eval_fallback.py) runs `happy` and `recover` ten times
each on Claude, with **one plan reused by every run**, so the three subtasks are the same.
Then it compares section 2 written by worker-2 (`happy`) with section 2 written by the fallback
worker after worker-2 failed (`recover`). Every run is saved to
[`docs/eval/fallback.jsonl`](eval/fallback.jsonl) as it finishes;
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

## Why worker-3 kept failing review, and the fix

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
output on this page predates the new planner prompt.

## v1.1: redos run one at a time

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

## Does the judge change its mind about the same text?

There are two ways to explain that drop: the judge's own noise, or section 2, which the judge
sees only in round 2. [`scripts/eval_judge.py`](../scripts/eval_judge.py) separates them. It writes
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

## v1.2: what the judge finds in sections it approves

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

## Would a last correction pass fix what the judge found?

v1.2 shows the reader the errors in approved sections but leaves them there. Before building a
correction step, [`scripts/eval_correct.py`](../scripts/eval_correct.py) measured one. It takes the
nine texts and the judge's notes already saved in `eval/judge.jsonl` and gives each section back
to a worker with its notes. Then Claude compares old and new text twice, and the pipeline's judge
scores the corrected sets twice (`eval/correct.jsonl`, $1.28).

**It fixes the errors that matter.** Neither check found a major problem left untouched:

| problems in the notes | really fixed | only a caveat added | partly | belongs to another section |
|---|---|---|---|---|
| major (change a figure or a decision), 14 | 11 / 10 | 1 / 2 | 1 / 1 | 1 / 1 |
| smaller, 23 / 24 | 17 / 19 | 5 / 3 | 1 / 2 | 0 / 0 |

(First check / second check.) The figures in the three financial sections were also redone by hand,
and all of them add up: the two wrong paybacks went from 7.6 to 11.8 months and from "under 2" to
about 3 years. In a third section the payback went from about 12 months to 3.5 years, because a saving
the judge doubted was taken out of the base case.

**It breaks little, but not nothing.** The errors come from fixing sections one by one:

- Set 2, section 1 was corrected first and says the budget has no pilot split. Section 2, corrected
  next, added one. Both checks caught this.
- Set 3, sections 1 and 2 got stricter conditions for phase 2. Section 3 still lists the old ones.
  The checks missed it; the judge saw it when scoring.
- The only new error the checks called major, twice, was a false alarm: the "invented" 4-hour
  baseline is in the plan, which the checker doesn't get to see.

**It has a price:**

- **Length.** The nine sections grew from 2,784 to 4,516 words (+62%), although the prompt asks to
  keep the length. The worst case more than doubled.
- **Money.** $0.050 per correction, so $0.15 for a run with three: it would almost double the $0.173 of a
  `happy` run, before any second review.
- **No clean result.** The judge still wrote criticism about every corrected section. The mean
  score went up by 0.8, up in 7 of 9 sections, but one point is within the judge's own noise.

**Limits:** one correction per section, nine texts, one task, and one model that writes, corrects,
checks and scores. Set 2's notes come from its second review, the one in which all three sections passed.

**What v1.3 does with this.** The pipeline has an optional `corrector` (scenario 16,
`--correct-below SCORE`, `Resilience.correct_below`) that rewrites only approved sections that scored
below the limit and carry notes. It uses the same prompt that was measured here.

- **Why 8:** in these texts, 5 of the 9 sections were approved with less than 8. They held 10 or 11 of
  the 14 major problems, both wrong paybacks among them, and the corrections really fixed 8. Correcting
  only those five would cost about $0.085 per run instead of $0.15.
- **That limit was picked on the same data that supports it,** so it was tried on new texts:
  [the next section](#v13-the-whole-pipeline-on-three-new-tasks). There it saved much less.
- **Contradictions between sections can still appear.** Each correction sees the ones before it, but an
  earlier section is not touched again when a later one changes. The set 2 case above would happen
  the same way.
- **Nobody reviews the new text.** The report says so and keeps the judge's notes, so the reader can
  check whether each one was dealt with.

## v1.3: the whole pipeline on three new tasks

The measurement above corrected saved texts, all for one task.
[`scripts/eval_corrector.py`](../scripts/eval_corrector.py) runs the full graph with
`correct_below=8` on three tasks it was not tuned on, one run each. Then Claude compares every
section before and after with the judge's notes (`eval/corrector.jsonl`, $1.36 recorded).

| task | judge's scores | rewritten | words in rewritten sections |
|---|---|---|---|
| second bakery location, EUR 120,000 | 6 / 7 / 6 | 3 of 3 | 910 -> 1,456 |
| four-day week at a 200-person accounting firm | 7 / 8 / 6 | 2 of 3 | 636 -> 949 |
| text-message reminders at a 12-doctor clinic | 7 / 7 / 7 | 3 of 3 | 869 -> 1,585 |

All three runs ended in `approve` and no correction failed. The clinic run also hit a real network
outage: two workers lost the connection three times in a row, so the fallback worker wrote their
sections (after two failed attempts of its own) and the corrector worked on those.

**It fixes the errors that matter, again:**

| problems in the notes | really fixed | only a caveat added | not fixed |
|---|---|---|---|
| major, in the 8 rewritten sections: 14 | 14 | 0 | 0 |
| smaller, in the 8 rewritten sections: 25 | 18 | 7 | 0 |
| smaller, in the section left alone: 4 | 0 | 0 | 4 |

This is one check per run. The budget allowed a second one only for the bakery. Both agree on what
was fixed and what only got a caveat, but not on what is major: the second also calls major the
costs held flat in years 2-3, which got a caveat. So "14 of 14" depends on one check's labels. The main figures were redone by hand and add
up: first-year revenue went from 446,000 to the correct 430,000, and the clinic's return went from
230% to 185% once the savings start with the rollout and staff time is counted.

**It still leaves small contradictions,** because earlier sections are not touched again:

- Clinic: section 1 quotes the consent wording that section 2 then changed (found by the check).
- Clinic: section 2 adds phone calls to ask for consent. Section 3, corrected later, leaves those
  hours out of its budget (found by the check).
- Accounting firm: section 3 now pays non-exempt staff for extra days instead of banking them.
  Section 1 still says extra days are banked, with no exception. The check missed this one.

**The limit of 8 hardly filters.** It rewrote 8 of 9 sections, against 5 of 9 in the texts it was
picked from. The section it left alone had no major problem, which agrees with the limit, but it is
one section. A limit of 7 would have rewritten 3 sections and left 7 of the 14 major problems.

**It costs more than estimated:** $0.054 per correction and $0.14 per run, not $0.085, on top of
$0.17 for the rest of the run. The rewritten sections grew by 65%.

So the corrector stays off by default. It is worth turning on when a wrong figure costs more than a
longer and dearer report.

**Limits:** three runs, one per task, and the same model writes, judges, corrects and checks. The
network cut several requests, and one cut halfway may be billed without being recorded, so the real
cost can be higher than $1.36.
