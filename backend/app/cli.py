from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import uvicorn

from app.adapters.generic_json import normalize_trace
from app.schemas import TraceImportRequest
from app.services.scoring import EmbeddingProvider, normalize_tool_input, score_steps

DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"


# -----------------------------------------------------------------------------
# CLI scoring adapter
# -----------------------------------------------------------------------------


@dataclass
class _ScoreStep:
    step_index: int
    kind: str
    role: str | None = None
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


# -----------------------------------------------------------------------------
# Commands
# -----------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2


def validate_command(args: argparse.Namespace) -> int:
    trace = _load_trace(args.trace_json)
    normalized = normalize_trace(trace)
    _emit_json(
        {
            "valid": True,
            "schema_version": normalized["schema_version"],
            "step_count": len(normalized["steps"]),
        }
    )
    return 0


def score_command(args: argparse.Namespace) -> int:
    trace = TraceImportRequest.model_validate(_load_trace(args.trace_json))
    _emit_json(score_trace(trace))
    return 0


def run_demo_command(args: argparse.Namespace) -> int:
    if args.demo == "deterministic":
        from app.runners.deterministic_invoice_demo import run_deterministic_invoice_demo

        trace = run_deterministic_invoice_demo()
    elif args.demo == "langgraph":
        from app.runners.langgraph_deterministic import run_langgraph_deterministic_demo

        trace = run_langgraph_deterministic_demo()
    else:
        from app.runners.langgraph_ollama_local import run_langgraph_ollama_demo

        trace = run_langgraph_ollama_demo(model=args.model)
    normalized = normalize_trace(trace)
    _write_or_print(normalized, args.out)
    return 0


def serve_command(args: argparse.Namespace) -> int:
    uvicorn.run("app.main:app", host=args.host, port=args.port)
    return 0


# -----------------------------------------------------------------------------
# Schema scoring
# -----------------------------------------------------------------------------


def score_trace(
    trace: TraceImportRequest,
    embedder: EmbeddingProvider | None = None,
) -> dict[str, Any]:
    steps = [
        _score_step(position, step)
        for position, step in enumerate(trace.steps, 1)
    ]
    scores = score_steps(trace.objective, steps, embedder)
    return {
        "schema_version": trace.schema_version,
        "title": trace.title,
        "scores": [score.__dict__ for score in scores],
    }


def _score_step(position: int, step: Any) -> _ScoreStep:
    return _ScoreStep(
        step_index=step.index or position,
        kind=step.kind,
        role=step.role,
        content=step.content,
        tool_name=step.tool_name,
        tool_input_json=(
            normalize_tool_input(step.tool_input)
            if step.tool_input is not None
            else None
        ),
        tool_output=step.tool_output,
        observation=step.observation,
        summary=step.summary,
        retry_of=step.retry_of,
        final_output=step.final_output,
        score_excluded=step.score_excluded,
        decision_action=step.decision_action,
        decision_arguments_json=(
            normalize_tool_input(step.decision_arguments)
            if step.decision_arguments is not None
            else None
        ),
        decision_rationale=step.decision_rationale,
    )


def _load_trace(path: str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("trace JSON must be an object")
    return data


def _write_or_print(payload: dict[str, Any], output_path: str | None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if output_path:
        Path(output_path).write_text(text, encoding="utf-8")
        return
    print(text, end="")


def _emit_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, separators=(",", ":"), sort_keys=True))


# -----------------------------------------------------------------------------
# Parser
# -----------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tracecollapse")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate")
    validate.add_argument("trace_json")
    validate.set_defaults(func=validate_command)

    score = subparsers.add_parser("score")
    score.add_argument("trace_json")
    score.set_defaults(func=score_command)

    run_demo = subparsers.add_parser("run-demo")
    run_demo.add_argument("demo", choices=["deterministic", "langgraph", "ollama"])
    run_demo.add_argument("--model", default=DEFAULT_OLLAMA_MODEL)
    run_demo.add_argument("--out")
    run_demo.set_defaults(func=run_demo_command)

    serve = subparsers.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", default=8000, type=int)
    serve.set_defaults(func=serve_command)

    return parser


if __name__ == "__main__":
    raise SystemExit(main())
