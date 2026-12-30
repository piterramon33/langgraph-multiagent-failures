"""Graph state, schemas and reducers shared by every agent."""

from __future__ import annotations

import operator
from typing import Annotated, Literal, Optional, TypedDict

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Structured outputs (used by both the Claude backend and the offline stub)
# ---------------------------------------------------------------------------


class SubTask(BaseModel):
    id: str = Field(description="Short stable id in snake_case, e.g. 'market_size'")
    title: str
    instructions: str


class Plan(BaseModel):
    subtasks: list[SubTask] = Field(description="Exactly three independent subtasks")


class ResultScore(BaseModel):
    subtask_id: str
    score: int = Field(description="Quality score from 0 to 10")
    issues: str = Field(description="What is wrong or missing; empty if nothing")


class JudgeReport(BaseModel):
    scores: list[ResultScore]
    summary: str


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

Status = Literal["ok", "failed"]


class WorkerResult(TypedDict):
    subtask_id: str
    worker: str  # which agent produced it, e.g. "worker-2" or "fallback-worker"
    status: Status
    output: str
    error: Optional[str]
    round: int


class Verdict(TypedDict):
    decision: Literal["approve", "approve_unreviewed", "revise", "approve_degraded", "reject"]
    reviewed_by: Literal["llm", "rules"]  # "rules" = LLM judge was down, only automatic checks ran
    decided_by: Literal["judge", "human"]  # "human" = a person overrode or confirmed the judge
    round: int
    scores: dict[str, int]
    missing: list[str]  # subtask ids with no result at all (every attempt failed)
    below_bar: list[str]  # produced, but scored below the bar in the final round; kept, flagged
    flagged: list[str]  # passed review, but the judge still wrote down problems; shown in the report
    corrected: list[str]  # flagged sections rewritten after the review; the judge didn't see the new text
    uncorrected: dict[str, str]  # corrections that failed (id -> why); the approved text was kept
    redo: list[str]  # subtask ids sent back for another attempt
    notes: dict[str, str]  # per-subtask feedback (judge issues or the worker's error)
    summary: str


def merge_results(left: list[WorkerResult], right: list[WorkerResult]) -> list[WorkerResult]:
    """Reducer keyed by subtask id: a newer result for the same subtask replaces the old one.

    This is what lets the recovery round overwrite a failed or low-quality result
    instead of appending a duplicate next to it.
    """
    merged = {r["subtask_id"]: r for r in left}
    for r in right:
        merged[r["subtask_id"]] = r
    return list(merged.values())


class PipelineState(TypedDict, total=False):
    task: str
    subtasks: list[SubTask]
    plan_source: Literal["llm", "template"]  # "template" = planner was down
    results: Annotated[list[WorkerResult], merge_results]
    verdict: Verdict
    round: int
    final_report: str


class Section(TypedDict):
    title: str
    output: str


class WorkerInput(TypedDict):
    """Private input for one worker invocation, delivered through ``Send``."""

    task: str
    subtask: SubTask
    worker: str
    round: int
    feedback: Optional[str]
    # Sections that already passed review. None for the parallel workers (they can't see
    # each other); the fallback worker gets them so its redo fits the rest of the answer.
    context: Optional[list[Section]]
