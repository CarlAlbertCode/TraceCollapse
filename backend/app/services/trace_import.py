from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from sqlmodel import Session

from app.config import get_settings
from app.models import CollapseEvent, Run, StepScore, TraceStep
from app.schemas import TraceImportRequest
from app.services.collapse import detect_collapse_events
from app.services.scoring import EmbeddingProvider, normalize_tool_input, score_steps


FORBIDDEN_KEYS = {
    "chain_of_thought",
    "hidden_chain_of_thought",
    "cot",
    "reasoning",
    "scratchpad",
    "internal_monologue",
    "thought",
    "thoughts",
}


# -----------------------------------------------------------------------------
# Trace import
# -----------------------------------------------------------------------------


def import_trace(
    session: Session,
    trace: TraceImportRequest,
    embedder: EmbeddingProvider | None = None,
) -> Run:
    _reject_hidden_fields(trace.model_dump())

    run = Run(
        id=str(uuid4()),
        schema_version=trace.schema_version,
        title=trace.title,
        objective=trace.objective,
        source=trace.source,
        step_count=len(trace.steps),
    )
    session.add(run)
    session.flush()

    steps = [
        _build_step(run.id, position, step)
        for position, step in enumerate(trace.steps, 1)
    ]
    session.add_all(steps)
    session.flush()

    scores = score_steps(run.objective, steps, embedder)
    session.add_all(
        StepScore(
            run_id=run.id,
            step_index=score.step_index,
            objective_integrity_score=score.objective_integrity_score,
            semantic_drift=score.semantic_drift,
            local_delta=score.local_delta,
            trajectory_coherence=score.trajectory_coherence,
            topic_shift_score=score.topic_shift_score,
            rolling_integrity=score.rolling_integrity,
            degradation_velocity=score.degradation_velocity,
            cumulative_drift_area=score.cumulative_drift_area,
            retry_loop_score=score.retry_loop_score,
            progress_stall_score=score.progress_stall_score,
            collapse_score=score.collapse_score,
        )
        for score in scores
    )
    session.add_all(
        CollapseEvent(
            run_id=run.id,
            start_index=event.start_index,
            end_index=event.end_index,
            max_score=event.max_score,
            reason=event.reason,
            primary_reason=event.primary_reason,
            contributing_signals_json=json.dumps(event.contributing_signals),
        )
        for event in detect_collapse_events(
            scores,
            threshold=get_settings().collapse_threshold,
            minimum_steps=get_settings().min_collapse_steps,
        )
    )

    session.commit()
    session.refresh(run)
    return run


def _build_step(run_id: str, position: int, step: Any) -> TraceStep:
    step_index = step.index or position
    return TraceStep(
        run_id=run_id,
        step_index=step_index,
        kind=step.kind,
        role=step.role,
        content=step.content,
        tool_name=step.tool_name,
        tool_input_json=_tool_input_json(step.tool_input),
        tool_output=step.tool_output,
        observation=step.observation,
        summary=step.summary,
        retry_of=step.retry_of,
        final_output=step.final_output,
        timestamp=step.timestamp,
        score_excluded=step.score_excluded,
        score_exclusion_reason=step.score_exclusion_reason,
        decision_action=step.decision_action,
        decision_arguments_json=_tool_input_json(step.decision_arguments),
        decision_rationale=step.decision_rationale,
    )


def _tool_input_json(tool_input: Any | None) -> str | None:
    if tool_input is None:
        return None
    return normalize_tool_input(tool_input)


def _reject_hidden_fields(value: Any) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in FORBIDDEN_KEYS:
                raise ValueError(f"hidden reasoning field is not allowed: {key}")
            _reject_hidden_fields(child)
    elif isinstance(value, list):
        for child in value:
            _reject_hidden_fields(child)
