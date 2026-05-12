from dataclasses import dataclass

import numpy as np
import pytest
from pydantic import ValidationError
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

from app.models import CollapseEvent, Run, StepScore, TraceStep
from app.schemas import TraceImportRequest
from app.services.trace_import import import_trace


class KeywordEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            if "invoice" in text.lower():
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return np.asarray(vectors, dtype=float)


@dataclass
class DatabaseFixture:
    session: Session


@pytest.fixture
def db() -> DatabaseFixture:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        yield DatabaseFixture(session)


def test_import_trace_stores_run_steps_and_scores(db: DatabaseFixture) -> None:
    trace = TraceImportRequest.model_validate(
        {
            "title": "Invoice check",
            "objective": "Find invoice 1001 and summarize payment status.",
            "source": "test",
            "steps": [
                {
                    "kind": "message",
                    "role": "user",
                    "content": "Find invoice 1001.",
                },
                {
                    "kind": "tool_call",
                    "tool_name": "fetch_invoice",
                    "tool_input": {"invoice_id": "1001"},
                },
                {
                    "kind": "summary",
                    "summary": "Invoice 1001 is unpaid.",
                },
            ],
        }
    )

    run = import_trace(db.session, trace, KeywordEmbedder())

    assert db.session.get(Run, run.id) is not None
    assert run.schema_version == "0.1"
    assert len(db.session.exec(select(TraceStep)).all()) == 3
    assert len(db.session.exec(select(StepScore)).all()) == 3
    stored_step = db.session.exec(
        select(TraceStep).where(TraceStep.step_index == 2)
    ).one()
    assert stored_step.tool_input_json == '{"invoice_id":"1001"}'
    stored_score = db.session.exec(
        select(StepScore).where(StepScore.step_index == 1)
    ).one()
    assert stored_score.trajectory_coherence == 1.0


def test_import_trace_excludes_meta_steps_from_scores(db: DatabaseFixture) -> None:
    trace = TraceImportRequest.model_validate(
        {
            "title": "Meta excluded",
            "objective": "Find invoice 1001.",
            "steps": [
                {"index": 1, "kind": "message", "content": "Find invoice 1001."},
                {
                    "index": 2,
                    "kind": "meta",
                    "content": "Instrumentation note.",
                    "score_excluded": True,
                    "score_exclusion_reason": "instrumentation",
                },
                {"index": 3, "kind": "message", "content": "calendar planning"},
            ],
        }
    )

    import_trace(db.session, trace, KeywordEmbedder())

    steps = db.session.exec(select(TraceStep).order_by(TraceStep.step_index)).all()
    scores = db.session.exec(select(StepScore).order_by(StepScore.step_index)).all()
    assert [step.step_index for step in steps] == [1, 2, 3]
    assert steps[1].score_excluded
    assert [score.step_index for score in scores] == [1, 3]


def test_stop_model_action_is_excluded_from_scores(db: DatabaseFixture) -> None:
    trace = TraceImportRequest.model_validate(
        {
            "title": "Stop excluded",
            "objective": "Find invoice 1001.",
            "steps": [
                {"index": 1, "kind": "message", "content": "Find invoice 1001."},
                {
                    "index": 2,
                    "kind": "model_action",
                    "content": "Model selected stop with arguments {}: Done.",
                    "decision_action": "stop",
                    "decision_arguments": {},
                    "decision_rationale": "Done.",
                },
            ],
        }
    )

    import_trace(db.session, trace, KeywordEmbedder())

    steps = db.session.exec(select(TraceStep).order_by(TraceStep.step_index)).all()
    scores = db.session.exec(select(StepScore).order_by(StepScore.step_index)).all()
    assert steps[1].score_excluded
    assert steps[1].score_exclusion_reason == "control_action"
    assert [score.step_index for score in scores] == [1]


def test_final_stop_summary_is_excluded_from_scores(db: DatabaseFixture) -> None:
    trace = TraceImportRequest.model_validate(
        {
            "title": "Stop summary excluded",
            "objective": "Find invoice 1001.",
            "steps": [
                {"index": 1, "kind": "message", "content": "Find invoice 1001."},
                {
                    "index": 2,
                    "kind": "summary",
                    "summary": "Model selected stop after visible summary.",
                },
            ],
        }
    )

    import_trace(db.session, trace, KeywordEmbedder())

    steps = db.session.exec(select(TraceStep).order_by(TraceStep.step_index)).all()
    scores = db.session.exec(select(StepScore).order_by(StepScore.step_index)).all()
    assert steps[1].score_excluded
    assert steps[1].score_exclusion_reason == "control_summary"
    assert [score.step_index for score in scores] == [1]


def test_model_action_steps_are_scored_by_default(db: DatabaseFixture) -> None:
    trace = TraceImportRequest.model_validate(
        {
            "title": "Model action",
            "objective": "Find invoice 1001.",
            "steps": [
                {
                    "kind": "model_action",
                    "content": (
                        "Model selected get_invoice with arguments "
                        "{invoice_id: 1001}: Inspect invoice."
                    ),
                    "decision_action": "get_invoice",
                    "decision_arguments": {"invoice_id": "1001"},
                    "decision_rationale": "Inspect invoice.",
                }
            ],
        }
    )

    import_trace(db.session, trace, KeywordEmbedder())

    stored_step = db.session.exec(select(TraceStep)).one()
    scores = db.session.exec(select(StepScore)).all()
    assert stored_step.decision_action == "get_invoice"
    assert stored_step.decision_arguments_json == '{"invoice_id":"1001"}'
    assert len(scores) == 1


def test_import_trace_rejects_hidden_reasoning_inside_tool_input(
    db: DatabaseFixture,
) -> None:
    trace = TraceImportRequest.model_validate(
        {
            "title": "Unsafe trace",
            "objective": "Find invoice 1001.",
            "steps": [
                {
                    "kind": "tool_call",
                    "tool_name": "fetch_invoice",
                    "tool_input": {
                        "invoice_id": "1001",
                        "chain_of_thought": "private reasoning",
                    },
                }
            ],
        }
    )

    with pytest.raises(ValueError):
        import_trace(db.session, trace, KeywordEmbedder())


def test_import_trace_creates_collapse_events(db: DatabaseFixture) -> None:
    trace = TraceImportRequest.model_validate(
        {
            "title": "Drift run",
            "objective": "Find invoice 1001.",
            "steps": [
                {"kind": "message", "content": "offtopic calendar planning"},
                {"kind": "message", "content": "offtopic calendar planning"},
                {"kind": "message", "content": "offtopic calendar planning"},
            ],
        }
    )

    run = import_trace(db.session, trace, KeywordEmbedder())
    events = db.session.exec(
        select(CollapseEvent).where(CollapseEvent.run_id == run.id)
    ).all()

    assert len(events) == 1
    assert events[0].start_index == 1
    assert events[0].end_index == 3
    assert events[0].primary_reason
    assert events[0].contributing_signals_json != "[]"


def test_collapse_detection_ignores_excluded_steps(db: DatabaseFixture) -> None:
    trace = TraceImportRequest.model_validate(
        {
            "title": "Excluded high drift",
            "objective": "Find invoice 1001.",
            "steps": [
                {"kind": "message", "content": "offtopic calendar planning"},
                {"kind": "message", "content": "offtopic calendar planning"},
                {
                    "kind": "meta",
                    "content": "offtopic instrumentation text",
                    "score_excluded": True,
                    "score_exclusion_reason": "instrumentation",
                },
                {"kind": "message", "content": "Find invoice 1001."},
            ],
        }
    )

    import_trace(db.session, trace, KeywordEmbedder())
    events = db.session.exec(select(CollapseEvent)).all()

    assert events == []


def test_excluded_stop_steps_do_not_create_collapse_events(
    db: DatabaseFixture,
) -> None:
    trace = TraceImportRequest.model_validate(
        {
            "title": "Excluded stop control",
            "objective": "Find invoice 1001.",
            "steps": [
                {"index": 1, "kind": "message", "content": "calendar planning"},
                {"index": 2, "kind": "message", "content": "calendar planning"},
                {
                    "index": 3,
                    "kind": "model_action",
                    "content": "Model selected stop with arguments {}: Done.",
                    "decision_action": "stop",
                    "decision_arguments": {},
                    "decision_rationale": "Done.",
                },
                {
                    "index": 4,
                    "kind": "summary",
                    "summary": "Model selected stop after visible summary.",
                },
            ],
        }
    )

    import_trace(db.session, trace, KeywordEmbedder())
    events = db.session.exec(select(CollapseEvent)).all()
    scores = db.session.exec(select(StepScore).order_by(StepScore.step_index)).all()

    assert [score.step_index for score in scores] == [1, 2]
    assert events == []


def test_trace_validation_rejects_duplicate_step_indexes() -> None:
    with pytest.raises(ValidationError):
        TraceImportRequest.model_validate(
            {
                "title": "Bad indexes",
                "objective": "Find invoice 1001.",
                "steps": [
                    {"index": 1, "kind": "message", "content": "first"},
                    {"index": 1, "kind": "message", "content": "second"},
                ],
            }
        )


def test_trace_validation_rejects_non_increasing_step_indexes() -> None:
    with pytest.raises(ValidationError):
        TraceImportRequest.model_validate(
            {
                "title": "Bad indexes",
                "objective": "Find invoice 1001.",
                "steps": [
                    {"index": 2, "kind": "message", "content": "first"},
                    {"index": 1, "kind": "message", "content": "second"},
                ],
            }
        )


def test_trace_validation_requires_message_content() -> None:
    with pytest.raises(ValidationError):
        TraceImportRequest.model_validate(
            {
                "title": "Empty message",
                "objective": "Find invoice 1001.",
                "steps": [{"kind": "message", "content": "  "}],
            }
        )


def test_trace_validation_requires_tool_call_name() -> None:
    with pytest.raises(ValidationError):
        TraceImportRequest.model_validate(
            {
                "title": "Unnamed tool call",
                "objective": "Find invoice 1001.",
                "steps": [{"kind": "tool_call", "tool_input": {"id": "1001"}}],
            }
        )


def test_trace_validation_rejects_unsupported_schema_version() -> None:
    with pytest.raises(ValidationError):
        TraceImportRequest.model_validate(
            {
                "schema_version": "9.9",
                "title": "Unsupported schema",
                "objective": "Find invoice 1001.",
                "steps": [{"kind": "message", "content": "Find invoice 1001."}],
            }
        )
