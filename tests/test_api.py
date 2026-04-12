from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.main import app


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json().get("status") == "ok"
    assert r.json().get("model_loaded") is True
    assert r.json().get("api_version")


def test_predict_and_metrics(client: TestClient):
    body = {
        "task_name": "Coding",
        "duration_hours": 8.0,
        "error_rate": 4.0,
    }
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    data = r.json()
    assert "prediction_id" in data
    assert "predicted_cost" in data
    assert isinstance(data.get("recommendations"), list)
    impact = data.get("modeled_business_impact") or {}
    assert "modeled_cost_reduction_pct" in impact
    assert "modeled_throughput_improvement_pct" in impact

    m = client.get("/metrics")
    assert m.status_code == 200
    assert "model" in m.json()


def test_simulate(client: TestClient):
    body = {
        "task_name": "Coding",
        "baseline_duration_hours": 10,
        "baseline_error_rate": 5,
        "scenarios": [
            {"duration_hours": 8, "error_rate": 3},
            {"duration_hours": 12, "error_rate": 6},
        ],
    }
    r = client.post("/simulate", json=body)
    assert r.status_code == 200
    payload = r.json()
    assert len(payload["scenarios"]) == 2
    assert "business_metrics" in payload["scenarios"][0]


def test_optimize_minimize(client: TestClient):
    r = client.post(
        "/optimize",
        json={"mode": "minimize_cost", "task_name": "Coding"},
    )
    assert r.status_code == 200
    out = r.json()
    assert "recommended_duration_hours" in out
    assert "business_metrics" in out
    assert "reference_state" in out


def test_feedback_roundtrip(client: TestClient):
    p = client.post(
        "/predict",
        json={"task_name": "Testing", "duration_hours": 5, "error_rate": 2},
    ).json()
    pid = p["prediction_id"]
    fb = client.post(
        "/feedback",
        json={"prediction_id": pid, "actual_cost_usd": float(p["predicted_cost"])},
    )
    assert fb.status_code == 200
