import json
import math

import numpy as np

from app import cli
from app.schemas import TraceImportRequest


class KeywordEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            lower = text.lower()
            if "offtopic" in lower:
                vectors.append([0.0, 1.0])
            elif "partial" in lower:
                vectors.append([0.5, math.sqrt(3) / 2])
            else:
                vectors.append([1.0, 0.0])
        return np.asarray(vectors, dtype=float)


def test_cli_validate_accepts_example_trace(capsys) -> None:
    code = cli.main(["validate", "../examples/basic_trace.json"])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert payload["schema_version"] == "0.1"


def test_cli_run_demo_deterministic_writes_valid_trace(tmp_path) -> None:
    output_path = tmp_path / "trace.json"

    code = cli.main(["run-demo", "deterministic", "--out", str(output_path)])

    assert code == 0
    trace = json.loads(output_path.read_text(encoding="utf-8"))
    assert trace["schema_version"] == "0.1"
    TraceImportRequest.model_validate(trace)


def test_cli_score_trace_uses_supplied_embedder() -> None:
    trace = TraceImportRequest.model_validate(
        {
            "title": "Score trace",
            "objective": "invoice objective",
            "steps": [
                {"kind": "message", "content": "invoice objective"},
                {"kind": "message", "content": "offtopic calendar"},
            ],
        }
    )

    payload = cli.score_trace(trace, KeywordEmbedder())

    assert payload["schema_version"] == "0.1"
    assert [score["step_index"] for score in payload["scores"]] == [1, 2]
    assert payload["scores"][1]["semantic_drift"] == 1.0
