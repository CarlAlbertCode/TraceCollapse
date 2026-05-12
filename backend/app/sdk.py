from __future__ import annotations

from typing import Any
from uuid import uuid4

from app.config import SUPPORTED_SCHEMA_VERSION
from app.runners.trace_recorder import TraceRecorder as _TraceRecorder


class TraceRecorder:
    """Small local helper for constructing TraceCollapse trace JSON."""

    def __init__(
        self,
        *,
        title: str,
        objective: str,
        source: str | None = None,
        run_id: str | None = None,
        schema_version: str = SUPPORTED_SCHEMA_VERSION,
    ) -> None:
        metadata = {
            "title": title,
            "schema_version": schema_version,
        }
        if source:
            metadata["source"] = source
        self._recorder = _TraceRecorder(
            run_id=run_id or str(uuid4()),
            objective=objective,
            metadata=metadata,
        )

    def log_message(self, role: str, content: str) -> None:
        self._recorder.log_message(role, content)

    def log_tool_call(
        self,
        tool_name: str,
        tool_input: dict[str, Any] | None,
        content: str,
    ) -> None:
        self._recorder.log_tool_call(tool_name, tool_input, content)

    def log_tool_output(self, tool_name: str, content: str) -> None:
        self._recorder.log_tool_output(tool_name, content)

    def log_observation(self, content: str) -> None:
        self._recorder.log_observation(content)

    def log_summary(self, content: str) -> None:
        self._recorder.log_summary(content)

    def log_final_output(self, content: str) -> None:
        self._recorder.log_final_output(content)

    def log_meta(self, content: str, reason: str) -> None:
        self._recorder.log_meta(content, reason)

    def log_model_action(
        self,
        action: str,
        arguments: dict[str, Any],
        rationale: str,
    ) -> None:
        self._recorder.log_model_action(action, arguments, rationale)

    def to_trace(self) -> dict[str, Any]:
        return self._recorder.to_trace()
