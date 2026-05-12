from dataclasses import dataclass

from app.services.collapse import detect_collapse_events


@dataclass
class Score:
    step_index: int
    collapse_score: float
    retry_loop_score: float = 0.0
    semantic_drift: float = 0.0
    topic_shift_score: float = 0.0
    progress_stall_score: float = 0.0
    degradation_velocity: float = 0.0


def test_detects_event_after_three_consecutive_high_scores() -> None:
    scores = [
        Score(1, 0.2),
        Score(2, 0.56, semantic_drift=0.6),
        Score(3, 0.7, retry_loop_score=0.5, semantic_drift=0.8),
        Score(4, 0.65, retry_loop_score=0.3, semantic_drift=0.7),
        Score(5, 0.4),
    ]

    events = detect_collapse_events(scores)

    assert len(events) == 1
    assert events[0].start_index == 2
    assert events[0].end_index == 4
    assert events[0].max_score == 0.7
    assert events[0].primary_reason in {"high semantic drift", "retry pressure"}
    assert "semantic_drift" in events[0].contributing_signals
    assert events[0].reason == events[0].primary_reason


def test_ignores_short_high_score_runs() -> None:
    scores = [
        Score(1, 0.8),
        Score(2, 0.7),
        Score(3, 0.2),
    ]

    assert detect_collapse_events(scores) == []
