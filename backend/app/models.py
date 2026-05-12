from datetime import datetime, timezone

from sqlalchemy import Column, Text
from sqlmodel import Field, SQLModel


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Run(SQLModel, table=True):
    id: str = Field(primary_key=True)
    schema_version: str = "0.1"
    title: str
    objective: str = Field(sa_column=Column(Text, nullable=False))
    source: str | None = None
    imported_at: datetime = Field(default_factory=utc_now)
    step_count: int = 0


class TraceStep(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    run_id: str = Field(index=True, foreign_key="run.id")
    step_index: int = Field(index=True)
    kind: str
    role: str | None = None
    content: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    tool_name: str | None = None
    tool_input_json: str | None = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )
    tool_output: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    observation: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    summary: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    retry_of: int | None = None
    final_output: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    timestamp: str | None = None
    score_excluded: bool = False
    score_exclusion_reason: str | None = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )
    decision_action: str | None = None
    decision_arguments_json: str | None = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )
    decision_rationale: str | None = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )


class StepScore(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    run_id: str = Field(index=True, foreign_key="run.id")
    step_index: int = Field(index=True)
    objective_integrity_score: float
    semantic_drift: float
    local_delta: float
    trajectory_coherence: float = 1.0
    topic_shift_score: float = 0.0
    rolling_integrity: float = 0.0
    degradation_velocity: float = 0.0
    cumulative_drift_area: float = 0.0
    retry_loop_score: float
    progress_stall_score: float = 0.0
    collapse_score: float


class CollapseEvent(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    run_id: str = Field(index=True, foreign_key="run.id")
    start_index: int
    end_index: int
    max_score: float
    reason: str = Field(sa_column=Column(Text, nullable=False))
    primary_reason: str = Field(
        default="", sa_column=Column(Text, nullable=False, default="")
    )
    contributing_signals_json: str = Field(
        default="[]", sa_column=Column(Text, nullable=False, default="[]")
    )
