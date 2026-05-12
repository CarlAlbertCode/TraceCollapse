from __future__ import annotations

from typing import Any

from app.adapters.generic_json import normalize_trace


def normalize_ollama_trace(trace: dict[str, Any]) -> dict[str, Any]:
    """Normalize a TraceCollapse Ollama demo trace.

    Ollama model decisions are already represented as visible model_action
    steps. This adapter validates that the trace conforms to schema 0.1 without
    adding any external tracing dependency.
    """

    return normalize_trace(trace)
