from __future__ import annotations

from typing import Any

from app.adapters.generic_json import normalize_trace


def normalize_langgraph_trace(trace: dict[str, Any]) -> dict[str, Any]:
    """Normalize a TraceRecorder-produced LangGraph demo trace.

    This is intentionally a pass-through adapter. TraceCollapse does not consume
    LangGraph internals directly; demos record visible steps into the normalized
    TraceCollapse schema first.
    """

    return normalize_trace(trace)
