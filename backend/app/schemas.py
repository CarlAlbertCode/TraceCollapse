from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.config import SUPPORTED_SCHEMA_VERSION


StepKind = Literal[
    "message",
    "tool_call",
    "tool_output",
    "observation",
    "summary",
    "retry",
    "final_output",
    "meta",
    "model_action",
]


# -----------------------------------------------------------------------------
# Trace schema 0.1
# -----------------------------------------------------------------------------


class TraceStepInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int | None = Field(default=None, ge=1)
    kind: StepKind
    role: str | None = None
    content: str | None = None
    tool_name: str | None = None
    tool_input: Any | None = None
    tool_output: str | None = None
    observation: str | None = None
    summary: str | None = None
    retry_of: int | None = Field(default=None, ge=1)
    final_output: str | None = None
    timestamp: str | None = None
    score_excluded: bool = False
    score_exclusion_reason: str | None = None
    decision_action: str | None = None
    decision_arguments: dict[str, Any] | None = None
    decision_rationale: str | None = None

    @model_validator(mode="after")
    def has_visible_payload(self) -> "TraceStepInput":
        self._apply_control_exclusions()
        self._validate_kind_payload()
        payload = [
            self.content,
            self.tool_name,
            self.tool_output,
            self.observation,
            self.summary,
            self.final_output,
            self.score_exclusion_reason,
            self.decision_action,
            self.decision_rationale,
        ]
        if not any(_has_text(value) for value in payload):
            raise ValueError("step must contain visible trace data")
        if self.score_excluded and not _has_text(self.score_exclusion_reason):
            raise ValueError("excluded step must include score_exclusion_reason")
        return self

    def _apply_control_exclusions(self) -> None:
        if self.kind == "model_action" and self.decision_action == "stop":
            self.score_excluded = True
            self.score_exclusion_reason = "control_action"
            return
        if self.kind in {"summary", "final_output"} and _is_control_summary(
            self.content,
            self.summary,
            self.final_output,
        ):
            self.score_excluded = True
            self.score_exclusion_reason = "control_summary"

    def _validate_kind_payload(self) -> None:
        if self.kind == "message" and not _has_text(self.content):
            raise ValueError("message step content must be non-empty")
        if self.kind == "tool_call" and not _has_text(self.tool_name):
            raise ValueError("tool_call step must include tool_name")
        if self.kind == "tool_output" and not (
            _has_text(self.tool_name)
            or _has_text(self.content)
            or _has_text(self.tool_output)
        ):
            raise ValueError("tool_output step must include tool_name or content")
        if self.kind == "observation" and not (
            _has_text(self.content) or _has_text(self.observation)
        ):
            raise ValueError("observation step content must be non-empty")
        if self.kind == "summary" and not (
            _has_text(self.content) or _has_text(self.summary)
        ):
            raise ValueError("summary step content must be non-empty")
        if self.kind == "final_output" and not (
            _has_text(self.content) or _has_text(self.final_output)
        ):
            raise ValueError("final_output step content must be non-empty")
        if self.kind == "meta":
            if not self.score_excluded:
                raise ValueError("meta step must be excluded from scoring")
            if not _has_text(self.score_exclusion_reason):
                raise ValueError("meta step must include score_exclusion_reason")
            if not _has_text(self.content):
                raise ValueError("meta step content must be non-empty")
        if self.kind == "model_action":
            if not _has_text(self.decision_action):
                raise ValueError("model_action step must include decision_action")
            if self.decision_arguments is None:
                raise ValueError("model_action step must include decision_arguments")
            if not _has_text(self.decision_rationale):
                raise ValueError("model_action step must include decision_rationale")
            if not _has_text(self.content):
                raise ValueError("model_action step content must be non-empty")


# -----------------------------------------------------------------------------
# Trace import request
# -----------------------------------------------------------------------------


class TraceImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = SUPPORTED_SCHEMA_VERSION
    title: str = Field(min_length=1)
    objective: str = Field(min_length=1)
    source: str | None = None
    steps: list[TraceStepInput] = Field(min_length=1)

    @field_validator("schema_version")
    @classmethod
    def supports_schema_version(cls, value: str) -> str:
        if value != SUPPORTED_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported schema_version {value!r}; "
                f"supported versions: {SUPPORTED_SCHEMA_VERSION}"
            )
        return value

    @model_validator(mode="after")
    def has_ordered_unique_step_indexes(self) -> "TraceImportRequest":
        indexes = [
            step.index if step.index is not None else position
            for position, step in enumerate(self.steps, 1)
        ]
        if len(indexes) != len(set(indexes)):
            raise ValueError("step indexes must be unique")
        if any(current >= following for current, following in zip(indexes, indexes[1:])):
            raise ValueError("step indexes must be strictly increasing")
        return self


# -----------------------------------------------------------------------------
# API responses
# -----------------------------------------------------------------------------


class RunSummary(BaseModel):
    id: str
    schema_version: str
    title: str
    objective: str
    source: str | None
    imported_at: str
    step_count: int


class TraceStepRead(BaseModel):
    id: int
    run_id: str
    step_index: int
    kind: str
    role: str | None
    content: str | None
    tool_name: str | None
    tool_input: Any | None
    tool_output: str | None
    observation: str | None
    summary: str | None
    retry_of: int | None
    final_output: str | None
    timestamp: str | None
    score_excluded: bool
    score_exclusion_reason: str | None
    decision_action: str | None
    decision_arguments: dict[str, Any] | None
    decision_rationale: str | None


class RunDetail(RunSummary):
    steps: list[TraceStepRead]


class StepScoreRead(BaseModel):
    step_index: int
    objective_integrity_score: float
    semantic_drift: float
    local_delta: float
    trajectory_coherence: float
    topic_shift_score: float
    rolling_integrity: float
    degradation_velocity: float
    cumulative_drift_area: float
    retry_loop_score: float
    progress_stall_score: float
    collapse_score: float


class CollapseEventRead(BaseModel):
    id: int
    run_id: str
    start_index: int
    end_index: int
    max_score: float
    reason: str
    primary_reason: str
    contributing_signals: list[str]


class AppConfigRead(BaseModel):
    tracecollapse_version: str
    schema_version: str
    scoring_config: dict[str, Any]


def _has_text(value: str | None) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_control_summary(*values: str | None) -> bool:
    text = " ".join(value.strip() for value in values if _has_text(value)).lower()
    return text.startswith("model selected stop")
