import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel
import yaml


TRACECOLLAPSE_VERSION = "0.1.0"
SUPPORTED_SCHEMA_VERSION = "0.1"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_COLLAPSE_THRESHOLD = 0.55
DEFAULT_MIN_COLLAPSE_STEPS = 3
DEFAULT_COLLAPSE_SCORE_WEIGHTS = {
    "semantic_drift": 0.65,
    "retry_loop_score": 0.15,
    "topic_shift_score": 0.10,
    "progress_stall_score": 0.05,
    "degradation_velocity": 0.05,
}


DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


# -----------------------------------------------------------------------------
# Runtime settings
# -----------------------------------------------------------------------------


class Settings(BaseModel):
    database_url: str = "sqlite:///./tracecollapse.db"
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    cors_origins: list[str] = DEFAULT_CORS_ORIGINS
    collapse_threshold: float = DEFAULT_COLLAPSE_THRESHOLD
    min_collapse_steps: int = DEFAULT_MIN_COLLAPSE_STEPS
    exclude_meta_steps: bool = True
    collapse_score_weights: dict[str, float] = DEFAULT_COLLAPSE_SCORE_WEIGHTS

    def scoring_config(self) -> dict[str, Any]:
        return {
            "embedding_model": self.embedding_model,
            "collapse_threshold": self.collapse_threshold,
            "min_collapse_steps": self.min_collapse_steps,
            "score_excluded_steps": True,
            "collapse_score_weights": dict(self.collapse_score_weights),
        }


@lru_cache
def get_settings() -> Settings:
    file_config = _read_config_file()
    origins = os.getenv("BACKEND_CORS_ORIGINS", ",".join(DEFAULT_CORS_ORIGINS))
    return Settings(
        database_url=os.getenv(
            "DATABASE_URL",
            str(file_config.get("database_url", "sqlite:///./tracecollapse.db")),
        ),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL",
            str(file_config.get("embedding_model", DEFAULT_EMBEDDING_MODEL)),
        ),
        cors_origins=[origin.strip() for origin in origins.split(",") if origin.strip()],
        collapse_threshold=float(
            file_config.get("collapse_threshold", DEFAULT_COLLAPSE_THRESHOLD)
        ),
        min_collapse_steps=int(
            file_config.get("min_collapse_steps", DEFAULT_MIN_COLLAPSE_STEPS)
        ),
        exclude_meta_steps=bool(file_config.get("exclude_meta_steps", True)),
        collapse_score_weights=_collapse_weights(file_config),
    )


# -----------------------------------------------------------------------------
# Local config file
# -----------------------------------------------------------------------------


def _read_config_file() -> dict[str, Any]:
    path = _config_path()
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"TraceCollapse config must be a mapping: {path}")
    return data


def _config_path() -> Path | None:
    env_path = os.getenv("TRACECOLLAPSE_CONFIG")
    if env_path:
        candidate = Path(env_path).expanduser()
        return candidate if candidate.exists() else None

    candidates: list[Path] = []
    for parent in [Path.cwd(), *Path.cwd().parents]:
        candidates.append(parent / "tracecollapse.config.yaml")
    for parent in Path(__file__).resolve().parents:
        candidates.append(parent / "tracecollapse.config.yaml")

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _collapse_weights(file_config: dict[str, Any]) -> dict[str, float]:
    raw = file_config.get("collapse_score_weights", {})
    if not isinstance(raw, dict):
        raw = {}
    weights = dict(DEFAULT_COLLAPSE_SCORE_WEIGHTS)
    for key in weights:
        if key in raw:
            weights[key] = float(raw[key])
    return weights
