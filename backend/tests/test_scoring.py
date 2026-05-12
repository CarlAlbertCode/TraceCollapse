import math
from dataclasses import dataclass

import numpy as np

from app.services.scoring import score_steps


@dataclass
class Step:
    step_index: int
    kind: str = "message"
    role: str | None = "assistant"
    content: str | None = None
    tool_name: str | None = None
    tool_input_json: str | None = None
    tool_output: str | None = None
    observation: str | None = None
    summary: str | None = None
    retry_of: int | None = None
    final_output: str | None = None
    score_excluded: bool = False
    decision_action: str | None = None
    decision_arguments_json: str | None = None
    decision_rationale: str | None = None


class KeywordEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            lower = text.lower()
            if "partial" in lower:
                vectors.append([0.5, math.sqrt(3) / 2])
            elif "offtopic" in lower:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([1.0, 0.0])
        return np.asarray(vectors, dtype=float)


def test_scores_integrity_drift_and_local_delta() -> None:
    steps = [
        Step(step_index=1, content="same invoice objective"),
        Step(step_index=2, content="partial invoice handoff"),
        Step(step_index=3, content="offtopic calendar cleanup"),
    ]

    scores = score_steps("invoice objective", steps, KeywordEmbedder())

    assert scores[0].objective_integrity_score == 1.0
    assert scores[0].semantic_drift == 0.0
    assert scores[0].local_delta == 0.0
    assert scores[1].objective_integrity_score == 0.5
    assert scores[1].semantic_drift == 0.5
    assert scores[1].local_delta == -0.5
    assert scores[1].trajectory_coherence == 0.5
    assert scores[1].topic_shift_score == 0.5
    assert scores[1].rolling_integrity == 0.75
    assert scores[1].degradation_velocity == 0.5
    assert scores[2].objective_integrity_score == 0.0
    assert scores[2].trajectory_coherence == 0.866025
    assert scores[2].cumulative_drift_area == 1.5
    assert scores[2].collapse_score == 0.688397


def test_retry_loop_score_uses_tool_and_input_inside_four_step_window() -> None:
    steps = [
        Step(
            step_index=index,
            kind="tool_call",
            tool_name="fetch_invoice",
            tool_input_json='{"invoice_id":"1001"}',
        )
        for index in range(1, 5)
    ]

    scores = score_steps("invoice objective", steps, KeywordEmbedder())

    assert [score.retry_loop_score for score in scores] == [
        0.0,
        0.333333,
        0.666667,
        1.0,
    ]


def test_retry_loop_score_resets_when_tool_input_changes() -> None:
    steps = [
        Step(
            step_index=1,
            kind="tool_call",
            tool_name="fetch_invoice",
            tool_input_json='{"invoice_id":"1001"}',
        ),
        Step(
            step_index=2,
            kind="tool_call",
            tool_name="fetch_invoice",
            tool_input_json='{"invoice_id":"1002"}',
        ),
    ]

    scores = score_steps("invoice objective", steps, KeywordEmbedder())

    assert [score.retry_loop_score for score in scores] == [0.0, 0.0]


def test_retry_loop_score_uses_repeated_visible_outputs() -> None:
    steps = [
        Step(
            step_index=index,
            kind="tool_output",
            tool_name="fetch_invoice",
            tool_output="temporary upstream error",
        )
        for index in range(1, 5)
    ]

    scores = score_steps("invoice objective", steps, KeywordEmbedder())

    assert [score.retry_loop_score for score in scores] == [
        0.0,
        0.333333,
        0.666667,
        1.0,
    ]


def test_progress_stall_score_rises_for_repeated_low_integrity_steps() -> None:
    steps = [
        Step(step_index=1, content="offtopic calendar cleanup"),
        Step(step_index=2, content="offtopic calendar cleanup"),
        Step(step_index=3, content="offtopic calendar cleanup"),
    ]

    scores = score_steps("invoice objective", steps, KeywordEmbedder())

    assert scores[0].progress_stall_score == 0.0
    assert scores[1].progress_stall_score == 0.5
    assert scores[2].progress_stall_score == 1.0


def test_score_steps_skips_score_excluded_steps_without_renumbering() -> None:
    steps = [
        Step(step_index=1, content="same invoice objective"),
        Step(step_index=2, kind="meta", content="instrumentation", score_excluded=True),
        Step(step_index=3, content="offtopic calendar cleanup"),
    ]

    scores = score_steps("invoice objective", steps, KeywordEmbedder())

    assert [score.step_index for score in scores] == [1, 3]
