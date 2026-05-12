import json

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from app.db import get_session
from app.models import CollapseEvent, Run, StepScore, TraceStep
from app.runners.deterministic_invoice_demo import run_deterministic_invoice_demo
from app.runners.langgraph_deterministic import run_langgraph_deterministic_demo
from app.runners.langgraph_ollama_local import (
    DEFAULT_MODEL,
    OllamaModelUnavailableError,
    OllamaUnavailableError,
    run_langgraph_ollama_demo,
)
from app.schemas import (
    CollapseEventRead,
    RunDetail,
    RunSummary,
    StepScoreRead,
    TraceImportRequest,
    TraceStepRead,
)
from app.services.trace_import import import_trace


router = APIRouter(prefix="/runs", tags=["runs"])


class OllamaDemoRequest(BaseModel):
    model: str = Field(default=DEFAULT_MODEL, min_length=1, max_length=120)


@router.get("", response_model=list[RunSummary])
def list_runs(session: Session = Depends(get_session)) -> list[RunSummary]:
    runs = session.exec(select(Run).order_by(Run.imported_at.desc())).all()
    return [_run_summary(run) for run in runs]


@router.post("/import", response_model=RunDetail)
def import_run(
    trace: TraceImportRequest,
    session: Session = Depends(get_session),
) -> RunDetail:
    try:
        run = import_trace(session, trace)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _run_detail(session, run)


@router.post("/demo/deterministic", response_model=RunDetail)
def run_deterministic_demo_route(
    session: Session = Depends(get_session),
) -> RunDetail:
    trace = run_deterministic_invoice_demo()
    return _import_trace_dict(session, trace)


@router.post("/demo/langgraph", response_model=RunDetail)
def run_langgraph_demo_route(
    session: Session = Depends(get_session),
) -> RunDetail:
    trace = run_langgraph_deterministic_demo()
    return _import_trace_dict(session, trace)


@router.post("/demo/ollama", response_model=RunDetail)
def run_ollama_demo_route(
    request: OllamaDemoRequest | None = None,
    session: Session = Depends(get_session),
) -> RunDetail:
    model = request.model if request else DEFAULT_MODEL
    try:
        trace = run_langgraph_ollama_demo(model=model)
    except (OllamaUnavailableError, OllamaModelUnavailableError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _import_trace_dict(session, trace)


@router.get("/{run_id}", response_model=RunDetail)
def get_run(run_id: str, session: Session = Depends(get_session)) -> RunDetail:
    run = session.get(Run, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    return _run_detail(session, run)


@router.get("/{run_id}/scores", response_model=list[StepScoreRead])
def get_scores(
    run_id: str,
    session: Session = Depends(get_session),
) -> list[StepScoreRead]:
    _require_run(session, run_id)
    scores = session.exec(
        select(StepScore)
        .where(StepScore.run_id == run_id)
        .order_by(StepScore.step_index)
    ).all()
    return [
        StepScoreRead(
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
    ]


@router.get("/{run_id}/events", response_model=list[CollapseEventRead])
def get_events(
    run_id: str,
    session: Session = Depends(get_session),
) -> list[CollapseEventRead]:
    _require_run(session, run_id)
    events = session.exec(
        select(CollapseEvent)
        .where(CollapseEvent.run_id == run_id)
        .order_by(CollapseEvent.start_index)
    ).all()
    return [
        CollapseEventRead(
            id=event.id or 0,
            run_id=event.run_id,
            start_index=event.start_index,
            end_index=event.end_index,
            max_score=event.max_score,
            reason=event.reason,
            primary_reason=event.primary_reason or event.reason,
            contributing_signals=_load_signals(event.contributing_signals_json),
        )
        for event in events
    ]


@router.delete("/{run_id}", status_code=204)
def delete_run(run_id: str, session: Session = Depends(get_session)) -> Response:
    run = _require_run(session, run_id)
    for model in (CollapseEvent, StepScore, TraceStep):
        rows = session.exec(select(model).where(model.run_id == run_id)).all()
        for row in rows:
            session.delete(row)
    session.delete(run)
    session.commit()
    return Response(status_code=204)


def _require_run(session: Session, run_id: str) -> Run:
    run = session.get(Run, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    return run


def _import_trace_dict(session: Session, trace: dict) -> RunDetail:
    try:
        request = TraceImportRequest.model_validate(trace)
        run = import_trace(session, request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _run_detail(session, run)


def _run_detail(session: Session, run: Run) -> RunDetail:
    steps = session.exec(
        select(TraceStep)
        .where(TraceStep.run_id == run.id)
        .order_by(TraceStep.step_index)
    ).all()
    return RunDetail(
        **_run_summary(run).model_dump(),
        steps=[_step_read(step) for step in steps],
    )


def _run_summary(run: Run) -> RunSummary:
    return RunSummary(
        id=run.id,
        schema_version=run.schema_version,
        title=run.title,
        objective=run.objective,
        source=run.source,
        imported_at=run.imported_at.isoformat(),
        step_count=run.step_count,
    )


def _step_read(step: TraceStep) -> TraceStepRead:
    return TraceStepRead(
        id=step.id or 0,
        run_id=step.run_id,
        step_index=step.step_index,
        kind=step.kind,
        role=step.role,
        content=step.content,
        tool_name=step.tool_name,
        tool_input=json.loads(step.tool_input_json) if step.tool_input_json else None,
        tool_output=step.tool_output,
        observation=step.observation,
        summary=step.summary,
        retry_of=step.retry_of,
        final_output=step.final_output,
        timestamp=step.timestamp,
        score_excluded=step.score_excluded,
        score_exclusion_reason=step.score_exclusion_reason,
        decision_action=step.decision_action,
        decision_arguments=(
            json.loads(step.decision_arguments_json)
            if step.decision_arguments_json
            else None
        ),
        decision_rationale=step.decision_rationale,
    )


def _load_signals(value: str) -> list[str]:
    try:
        signals = json.loads(value)
    except json.JSONDecodeError:
        return []
    if not isinstance(signals, list):
        return []
    return [signal for signal in signals if isinstance(signal, str)]
