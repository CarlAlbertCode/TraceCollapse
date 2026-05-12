import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from app.db import get_session
from app.main import create_app
from app.routes import runs as run_routes
from app.runners.langgraph_ollama_local import OllamaUnavailableError
from app.services import scoring


class KeywordEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            if "invoice" in text.lower():
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return np.asarray(vectors, dtype=float)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)

    def override_get_session():
        with Session(engine) as session:
            yield session

    app = create_app()
    app.dependency_overrides[get_session] = override_get_session
    monkeypatch.setattr(scoring, "get_embedder", lambda: KeywordEmbedder())
    return TestClient(app)


def test_health_route(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_config_route_returns_scoring_config(client: TestClient) -> None:
    response = client.get("/config")

    assert response.status_code == 200
    payload = response.json()
    assert payload["tracecollapse_version"] == "0.1.0"
    assert payload["schema_version"] == "0.1"
    assert payload["scoring_config"]["collapse_threshold"] == 0.55
    assert payload["scoring_config"]["score_excluded_steps"] is True


def test_run_routes_import_read_scores_events_and_delete(
    client: TestClient,
) -> None:
    trace = {
        "title": "Route drift run",
        "objective": "Find invoice 1001.",
        "source": "route-test",
        "steps": [
            {"kind": "message", "content": "calendar planning"},
            {"kind": "message", "content": "calendar planning"},
            {"kind": "message", "content": "calendar planning"},
        ],
    }

    import_response = client.post("/runs/import", json=trace)
    assert import_response.status_code == 200
    imported = import_response.json()
    run_id = imported["id"]
    assert imported["schema_version"] == "0.1"
    assert imported["step_count"] == 3

    list_response = client.get("/runs")
    assert list_response.status_code == 200
    assert [run["id"] for run in list_response.json()] == [run_id]

    detail_response = client.get(f"/runs/{run_id}")
    assert detail_response.status_code == 200
    assert len(detail_response.json()["steps"]) == 3

    scores_response = client.get(f"/runs/{run_id}/scores")
    assert scores_response.status_code == 200
    scores = scores_response.json()
    assert len(scores) == 3
    assert scores[0]["trajectory_coherence"] == 1.0
    assert scores[2]["progress_stall_score"] == 1.0

    events_response = client.get(f"/runs/{run_id}/events")
    assert events_response.status_code == 200
    events = events_response.json()
    assert len(events) == 1
    assert events[0]["primary_reason"]
    assert events[0]["contributing_signals"]

    delete_response = client.delete(f"/runs/{run_id}")
    assert delete_response.status_code == 204

    missing_response = client.get(f"/runs/{run_id}")
    assert missing_response.status_code == 404


def test_deterministic_demo_route_imports_run(client: TestClient) -> None:
    response = client.post("/runs/demo/deterministic")

    assert response.status_code == 200
    imported = response.json()
    assert imported["source"] == "local-deterministic-demo"
    assert imported["step_count"] >= 10

    scores_response = client.get(f"/runs/{imported['id']}/scores")
    assert scores_response.status_code == 200
    assert len(scores_response.json()) == imported["step_count"]


def test_langgraph_demo_route_imports_run(client: TestClient) -> None:
    response = client.post("/runs/demo/langgraph")

    assert response.status_code == 200
    imported = response.json()
    assert imported["source"] == "local-langgraph-demo"
    assert imported["step_count"] >= 10


def test_ollama_demo_route_returns_503_when_unavailable(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(model: str):
        raise OllamaUnavailableError(
            "Ollama is unavailable at http://localhost:11434."
        )

    monkeypatch.setattr(run_routes, "run_langgraph_ollama_demo", unavailable)

    response = client.post("/runs/demo/ollama", json={"model": "qwen2.5:3b"})

    assert response.status_code == 503
    assert "localhost:11434" in response.json()["detail"]
