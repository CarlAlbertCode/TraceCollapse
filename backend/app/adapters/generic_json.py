from __future__ import annotations

from typing import Any

from app.schemas import TraceImportRequest


def normalize_trace(trace: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize TraceCollapse schema 0.1 JSON."""

    request = TraceImportRequest.model_validate(trace)
    return request.model_dump(mode="json", exclude_none=True)
