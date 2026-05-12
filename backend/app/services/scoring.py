from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import numpy as np

from app.config import get_settings
from app.services.embeddings import get_embedder


class EmbeddingProvider(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        ...


class ScoringStep(Protocol):
    step_index: int
    kind: str
    role: str | None
    content: str | None
    tool_name: str | None
    tool_input_json: str | None
    tool_output: str | None
    observation: str | None
    summary: str | None
    retry_of: int | None
    final_output: str | None
    score_excluded: bool
    decision_action: str | None
    decision_arguments_json: str | None
    decision_rationale: str | None


@dataclass(frozen=True)
class StepScoreValues:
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


# -----------------------------------------------------------------------------
# Step text
# -----------------------------------------------------------------------------


def build_step_text(step: ScoringStep) -> str:
    parts: list[str] = [f"kind: {step.kind}"]
    if step.role:
        parts.append(f"role: {step.role}")
    if step.content:
        parts.append(f"content: {step.content}")
    if step.tool_name:
        parts.append(f"tool: {step.tool_name}")
    if step.tool_input_json:
        parts.append(f"tool_input: {step.tool_input_json}")
    if step.tool_output:
        parts.append(f"tool_output: {step.tool_output}")
    if step.observation:
        parts.append(f"observation: {step.observation}")
    if step.summary:
        parts.append(f"summary: {step.summary}")
    if step.retry_of is not None:
        parts.append(f"retry_of: {step.retry_of}")
    if step.final_output:
        parts.append(f"final_output: {step.final_output}")
    decision_action = getattr(step, "decision_action", None)
    decision_arguments_json = getattr(step, "decision_arguments_json", None)
    decision_rationale = getattr(step, "decision_rationale", None)
    if decision_action:
        parts.append(f"decision_action: {decision_action}")
    if decision_arguments_json:
        parts.append(f"decision_arguments: {decision_arguments_json}")
    if decision_rationale:
        parts.append(f"decision_rationale: {decision_rationale}")
    return "\n".join(parts)


def normalize_tool_input(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def tool_input_hash(tool_input_json: str | None) -> str:
    normalized = normalize_tool_input(json.loads(tool_input_json or "null"))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


# -----------------------------------------------------------------------------
# Scoring
# -----------------------------------------------------------------------------


def score_steps(
    objective: str,
    steps: Sequence[ScoringStep],
    embedder: EmbeddingProvider | None = None,
) -> list[StepScoreValues]:
    scored_steps = [step for step in steps if not getattr(step, "score_excluded", False)]
    if not scored_steps:
        return []

    settings = get_settings()
    model = embedder or get_embedder()
    step_texts = [build_step_text(step) for step in scored_steps]
    vectors = model.encode([objective, *step_texts])
    objective_vector = vectors[0]
    step_vectors = vectors[1:]
    retry_scores = _retry_loop_scores(scored_steps)
    integrities = [
        _cosine_similarity(objective_vector, step_vector) for step_vector in step_vectors
    ]
    semantic_drifts = [1.0 - integrity for integrity in integrities]
    trajectory_coherences = _trajectory_coherences(step_vectors)
    topic_shift_scores = [1.0 - coherence for coherence in trajectory_coherences]
    rolling_integrities = _rolling_means(integrities, window_size=3)
    degradation_velocities = _degradation_velocities(integrities)
    cumulative_drift_areas = _cumulative_sums(semantic_drifts)
    progress_stall_scores = _progress_stall_scores(
        integrities,
        trajectory_coherences,
    )

    scores: list[StepScoreValues] = []
    for index, step in enumerate(scored_steps):
        integrity = integrities[index]
        semantic_drift = semantic_drifts[index]
        local_delta = 0.0 if index == 0 else integrity - integrities[index - 1]
        retry_loop_score = retry_scores[index]
        progress_stall_score = progress_stall_scores[index]
        collapse_score = _collapse_score(
            semantic_drift=semantic_drift,
            retry_loop_score=retry_loop_score,
            topic_shift_score=topic_shift_scores[index],
            progress_stall_score=progress_stall_score,
            degradation_velocity=degradation_velocities[index],
            weights=settings.collapse_score_weights,
        )
        scores.append(
            StepScoreValues(
                step_index=step.step_index,
                objective_integrity_score=round(integrity, 6),
                semantic_drift=round(semantic_drift, 6),
                local_delta=round(local_delta, 6),
                trajectory_coherence=round(trajectory_coherences[index], 6),
                topic_shift_score=round(topic_shift_scores[index], 6),
                rolling_integrity=round(rolling_integrities[index], 6),
                degradation_velocity=round(degradation_velocities[index], 6),
                cumulative_drift_area=round(cumulative_drift_areas[index], 6),
                retry_loop_score=round(retry_loop_score, 6),
                progress_stall_score=round(progress_stall_score, 6),
                collapse_score=round(collapse_score, 6),
            )
        )
    return scores


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        return 0.0
    return max(-1.0, min(1.0, float(np.dot(left, right) / denominator)))


def _trajectory_coherences(step_vectors: np.ndarray) -> list[float]:
    coherences: list[float] = []
    for index, vector in enumerate(step_vectors):
        if index == 0:
            coherences.append(1.0)
            continue
        coherences.append(_cosine_similarity(step_vectors[index - 1], vector))
    return coherences


def _rolling_means(values: Sequence[float], window_size: int) -> list[float]:
    means: list[float] = []
    for index in range(len(values)):
        window = values[max(0, index - window_size + 1) : index + 1]
        means.append(sum(window) / len(window))
    return means


def _degradation_velocities(integrities: Sequence[float]) -> list[float]:
    velocities: list[float] = []
    for index, integrity in enumerate(integrities):
        if index == 0:
            velocities.append(0.0)
            continue
        velocities.append(integrities[index - 1] - integrity)
    return velocities


def _cumulative_sums(values: Sequence[float]) -> list[float]:
    total = 0.0
    sums: list[float] = []
    for value in values:
        total += value
        sums.append(total)
    return sums


def _progress_stall_scores(
    integrities: Sequence[float],
    trajectory_coherences: Sequence[float],
    window_size: int = 3,
) -> list[float]:
    scores: list[float] = []
    for index in range(len(integrities)):
        start = max(0, index - window_size + 1)
        integrity_window = integrities[start : index + 1]
        transition_window = trajectory_coherences[max(1, start) : index + 1]
        if not transition_window:
            scores.append(0.0)
            continue

        rolling_integrity = sum(integrity_window) / len(integrity_window)
        mean_coherence = sum(transition_window) / len(transition_window)
        low_integrity_pressure = _clamp01((0.55 - rolling_integrity) / 0.55)
        coherence_pressure = _clamp01((mean_coherence - 0.75) / 0.25)
        repeated_step_pressure = _clamp01(len(transition_window) / 2)
        scores.append(
            low_integrity_pressure * coherence_pressure * repeated_step_pressure
        )
    return scores


def _collapse_score(
    semantic_drift: float,
    retry_loop_score: float,
    topic_shift_score: float,
    progress_stall_score: float,
    degradation_velocity: float,
    weights: dict[str, float],
) -> float:
    degradation_pressure = max(0.0, degradation_velocity)
    return (
        weights["semantic_drift"] * _clamp01(semantic_drift)
        + weights["retry_loop_score"] * _clamp01(retry_loop_score)
        + weights["topic_shift_score"] * _clamp01(topic_shift_score)
        + weights["progress_stall_score"] * _clamp01(progress_stall_score)
        + weights["degradation_velocity"] * _clamp01(degradation_pressure)
    )


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _retry_loop_scores(steps: Sequence[ScoringStep]) -> list[float]:
    signature_groups: list[list[str]] = []
    for step in steps:
        signatures: list[str] = []
        if step.tool_name and step.tool_input_json is not None:
            signatures.append(
                f"tool_input:{step.tool_name}:{tool_input_hash(step.tool_input_json)}"
            )
        content_signature = _visible_output_signature(step)
        if content_signature:
            signatures.append(content_signature)
        signature_groups.append(signatures)

    scores: list[float] = []
    for index, signatures in enumerate(signature_groups):
        if not signatures:
            scores.append(0.0)
            continue
        window = signature_groups[max(0, index - 3) : index + 1]
        score = max(
            _repeat_score(signature, window)
            for signature in signatures
        )
        scores.append(score)
    return scores


def _repeat_score(signature: str, window: Sequence[Sequence[str]]) -> float:
    repeats = sum(1 for group in window if signature in group)
    return _clamp01((repeats - 1) / 3)


def _visible_output_signature(step: ScoringStep) -> str | None:
    values: list[str] = []
    for value in (step.tool_output, step.observation):
        if value and value.strip():
            values.append(value)
    if step.kind in {"tool_output", "observation"} and step.content:
        values.append(step.content)
    if not values:
        return None

    normalized = "\n".join(_normalize_visible_text(value) for value in values)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"visible_output:{digest}"


def _normalize_visible_text(value: str) -> str:
    return " ".join(value.split())
