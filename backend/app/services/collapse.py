from dataclasses import dataclass
from typing import Protocol, Sequence


class CollapseScore(Protocol):
    step_index: int
    collapse_score: float
    retry_loop_score: float
    semantic_drift: float
    topic_shift_score: float
    progress_stall_score: float
    degradation_velocity: float


@dataclass(frozen=True)
class CollapseEventValues:
    start_index: int
    end_index: int
    max_score: float
    primary_reason: str
    contributing_signals: list[str]

    @property
    def reason(self) -> str:
        return self.primary_reason


# -----------------------------------------------------------------------------
# Collapse detection
# -----------------------------------------------------------------------------


def detect_collapse_events(
    scores: Sequence[CollapseScore],
    threshold: float = 0.55,
    minimum_steps: int = 3,
) -> list[CollapseEventValues]:
    events: list[CollapseEventValues] = []
    current: list[CollapseScore] = []

    for score in scores:
        if score.collapse_score > threshold:
            current.append(score)
            continue
        _append_event(events, current, threshold, minimum_steps)
        current = []

    _append_event(events, current, threshold, minimum_steps)
    return events


def _append_event(
    events: list[CollapseEventValues],
    candidate: Sequence[CollapseScore],
    threshold: float,
    minimum_steps: int,
) -> None:
    if len(candidate) < minimum_steps:
        return

    max_score = max(score.collapse_score for score in candidate)
    signal_values = _signal_values(candidate)
    contributing_signals = [
        signal
        for signal, value in signal_values.items()
        if value >= SIGNAL_THRESHOLDS[signal]
    ]
    if not contributing_signals:
        contributing_signals = ["semantic_drift"]
    primary_signal = max(
        contributing_signals,
        key=lambda signal: signal_values[signal] / SIGNAL_THRESHOLDS[signal],
    )
    events.append(
        CollapseEventValues(
            start_index=candidate[0].step_index,
            end_index=candidate[-1].step_index,
            max_score=round(max_score, 6),
            primary_reason=PRIMARY_REASONS[primary_signal],
            contributing_signals=contributing_signals,
        )
    )


SIGNAL_THRESHOLDS = {
    "semantic_drift": 0.55,
    "retry_loop": 0.34,
    "topic_shift": 0.35,
    "progress_stall": 0.45,
    "degradation_velocity": 0.15,
}

PRIMARY_REASONS = {
    "semantic_drift": "high semantic drift",
    "retry_loop": "retry pressure",
    "topic_shift": "topic shift",
    "progress_stall": "progress stall",
    "degradation_velocity": "integrity degradation",
}


def _signal_values(candidate: Sequence[CollapseScore]) -> dict[str, float]:
    return {
        "semantic_drift": max(score.semantic_drift for score in candidate),
        "retry_loop": max(score.retry_loop_score for score in candidate),
        "topic_shift": max(score.topic_shift_score for score in candidate),
        "progress_stall": max(score.progress_stall_score for score in candidate),
        "degradation_velocity": max(
            max(0.0, score.degradation_velocity) for score in candidate
        ),
    }
