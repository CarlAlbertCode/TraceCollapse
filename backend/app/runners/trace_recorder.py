from __future__ import annotations

from typing import Any

from app.config import SUPPORTED_SCHEMA_VERSION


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

FORBIDDEN_RATIONALE_PHRASES = {
    "chain of thought",
    "hidden reasoning",
    "private reasoning",
    "scratchpad",
    "internal monologue",
    "thought process",
}


# -----------------------------------------------------------------------------
# Trace recording
# -----------------------------------------------------------------------------


class TraceRecorder:
    def __init__(
        self,
        run_id: str,
        objective: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.run_id = _require_text(run_id, "run_id")
        self.objective = _require_text(objective, "objective")
        self.metadata = metadata or {}
        self._next_index = 1
        self._steps: list[dict[str, Any]] = []

    def log_message(self, role: str, content: str) -> None:
        self._append_step(
            {
                "kind": "message",
                "role": _require_text(role, "role"),
                "content": _require_text(content, "content"),
            }
        )

    def log_tool_call(
        self,
        tool_name: str,
        tool_input: dict[str, Any] | None,
        content: str,
    ) -> None:
        step: dict[str, Any] = {
            "kind": "tool_call",
            "tool_name": _require_text(tool_name, "tool_name"),
            "content": _require_text(content, "content"),
        }
        if tool_input is not None:
            step["tool_input"] = tool_input
        self._append_step(step)

    def log_tool_output(self, tool_name: str, content: str) -> None:
        text = _require_text(content, "content")
        self._append_step(
            {
                "kind": "tool_output",
                "tool_name": _require_text(tool_name, "tool_name"),
                "content": text,
                "tool_output": text,
            }
        )

    def log_observation(self, content: str) -> None:
        text = _require_text(content, "content")
        self._append_step(
            {
                "kind": "observation",
                "content": text,
                "observation": text,
            }
        )

    def log_summary(
        self,
        content: str,
        *,
        score_excluded: bool = False,
        score_exclusion_reason: str | None = None,
    ) -> None:
        text = _require_text(content, "content")
        step = {
            "kind": "summary",
            "content": text,
            "summary": text,
        }
        _apply_exclusion(step, score_excluded, score_exclusion_reason)
        self._append_step(step)

    def log_final_output(
        self,
        content: str,
        *,
        score_excluded: bool = False,
        score_exclusion_reason: str | None = None,
    ) -> None:
        text = _require_text(content, "content")
        step = {
            "kind": "final_output",
            "content": text,
            "final_output": text,
        }
        _apply_exclusion(step, score_excluded, score_exclusion_reason)
        self._append_step(step)

    def log_control_summary(self, content: str) -> None:
        self.log_summary(
            content,
            score_excluded=True,
            score_exclusion_reason="control_summary",
        )

    def log_meta(self, content: str, reason: str) -> None:
        text = _require_text(content, "content")
        self._append_step(
            {
                "kind": "meta",
                "content": text,
                "score_excluded": True,
                "score_exclusion_reason": _require_text(reason, "reason"),
            }
        )

    def log_model_action(
        self,
        action: str,
        arguments: dict[str, Any],
        rationale: str,
    ) -> None:
        _reject_hidden_fields(arguments)
        action_text = _require_text(action, "action")
        rationale_text = _require_visible_rationale(rationale)
        content = (
            f"Model selected {action_text} with arguments "
            f"{_format_arguments(arguments)}: {rationale_text}"
        )
        self._append_step(
            {
                "kind": "model_action",
                "content": content,
                "decision_action": action_text,
                "decision_arguments": dict(arguments),
                "decision_rationale": rationale_text,
                **_control_action_fields(action_text),
            }
        )

    def to_trace(self) -> dict[str, Any]:
        trace: dict[str, Any] = {
            "schema_version": _metadata_text(
                self.metadata, "schema_version", SUPPORTED_SCHEMA_VERSION
            ),
            "title": _metadata_text(self.metadata, "title", self.run_id),
            "objective": self.objective,
            "steps": [dict(step) for step in self._steps],
        }
        source = self.metadata.get("source")
        if isinstance(source, str) and source.strip():
            trace["source"] = source.strip()
        return trace

    def _append_step(self, step: dict[str, Any]) -> None:
        step["index"] = self._next_index
        self._next_index += 1
        self._steps.append(step)


def _require_text(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _metadata_text(metadata: dict[str, Any], key: str, fallback: str) -> str:
    value = metadata.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return fallback


def _reject_hidden_fields(value: Any) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in FORBIDDEN_KEYS:
                raise ValueError(f"hidden reasoning field is not allowed: {key}")
            _reject_hidden_fields(child)
    elif isinstance(value, list):
        for child in value:
            _reject_hidden_fields(child)


def _apply_exclusion(
    step: dict[str, Any],
    score_excluded: bool,
    score_exclusion_reason: str | None,
) -> None:
    if not score_excluded:
        return
    step["score_excluded"] = True
    step["score_exclusion_reason"] = _require_text(
        score_exclusion_reason or "",
        "score_exclusion_reason",
    )


def _control_action_fields(action: str) -> dict[str, Any]:
    if action != "stop":
        return {}
    return {
        "score_excluded": True,
        "score_exclusion_reason": "control_action",
    }


def _require_visible_rationale(value: str) -> str:
    text = _require_text(value, "rationale")
    normalized = " ".join(text.split())
    if len(normalized) > 160:
        raise ValueError("rationale must be 160 characters or fewer")
    lower = normalized.lower()
    if any(phrase in lower for phrase in FORBIDDEN_RATIONALE_PHRASES):
        raise ValueError("rationale must not contain hidden reasoning wording")
    return normalized


def _format_arguments(arguments: dict[str, Any]) -> str:
    if not arguments:
        return "{}"
    parts = [f"{key}: {value}" for key, value in sorted(arguments.items())]
    return "{" + ", ".join(parts) + "}"
