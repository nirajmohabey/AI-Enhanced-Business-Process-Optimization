from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.main import app

TOKENS = {"first": "a" * 32, "second": "b" * 32}
AUTH = {"Authorization": f"Bearer {TOKENS['first']}"}
CURRENT = {"task_name": "Coding", "current_duration_hours": 12, "current_error_rate": 5}
PREDICT = {"task_name": "Coding", "duration_hours": 5, "error_rate": 2}


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("BPO_TRUSTED_CLIENTS", json.dumps(TOKENS))
        patch.setenv("BPO_PREDICTIONS_LOG_PATH", str(tmp_path_factory.mktemp("telemetry") / "test.sqlite3"))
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
        headers=AUTH,
        json={"mode": "minimize_cost", **CURRENT},
    )
    assert r.status_code == 200
    out = r.json()
    assert 9 <= out["recommended_duration_hours"] <= 12
    assert out["reference_state"]["duration_hours"] == 12
    assert "business_metrics" in out
    assert "reference_state" in out


@pytest.mark.parametrize("change", [{"current_duration_hours": None}, {"current_duration_hours": 24}])
def test_optimize_needs_a_known_current_state(client, change):
    assert client.post("/optimize", headers=AUTH, json={**CURRENT, **change}).status_code == 422


def test_error_rate_saving_is_not_invented(client):
    body = {"task_name": "Coding", "duration_hours": 10, "error_rate": 9}
    recs = {r["id"]: r for r in client.post("/predict", json=body).json()["recommendations"]}
    assert recs["reduce_error_rate"]["estimated_impact_usd"] is None


def test_feedback_roundtrip(client: TestClient):
    p = client.post(
        "/predict",
        headers=AUTH,
        json={"task_name": "Testing", "duration_hours": 5, "error_rate": 2},
    ).json()
    pid = p["prediction_id"]
    fb = client.post(
        "/feedback",
        headers=AUTH,
        json={"prediction_id": pid, "actual_cost_usd": float(p["predicted_cost"])},
    )
    assert fb.status_code == 200


def test_anonymous_preview_is_not_telemetry(client):
    recent = len(app.state.drift_detector._recent)
    response = client.post("/predict", json=PREDICT)
    assert response.status_code == 200 and response.json()["prediction_id"] is None
    assert len(app.state.drift_detector._recent) == recent
    assert client.post("/feedback", json={}).status_code == 401
    assert client.post("/optimize", json={}).status_code == 401
    assert client.post("/predict", json=PREDICT, headers={"Authorization": "Bearer invalid"}).status_code == 401


def test_single_use_feedback_bound_to_principal(client):
    pid = client.post("/predict", headers=AUTH, json=PREDICT).json()["prediction_id"]
    data = {"prediction_id": pid, "actual_cost_usd": 120}
    other = {"Authorization": f"Bearer {TOKENS['second']}"}
    assert client.post("/feedback", headers=other, json=data).status_code == 404
    for bad in ["NaN", "Infinity", -1, 1_000_001]:
        assert client.post("/feedback", headers=AUTH, json={**data, "actual_cost_usd": bad}).status_code == 422
    assert client.post("/feedback", headers=AUTH, json=data).status_code == 200
    assert client.post("/feedback", headers=AUTH, json=data).status_code == 404


@pytest.mark.parametrize("name", ["", "  ", "x" * 201, "A\nB", "A\rB", "A\x00B", "A\x1bB"])
def test_invalid_task_names(client, name):
    data = {"task_name": name, "baseline_duration_hours": 5, "baseline_error_rate": 2,
            "scenarios": [{"duration_hours": 4, "error_rate": 1}]}
    assert client.post("/simulate", json=data).status_code == 422
    assert client.post("/predict", json={**PREDICT, "task_name": name}).status_code == 422


def test_body_limits_before_parsing(client):
    assert client.post("/simulate", content=b"a" * 16385).status_code == 413
    assert client.post("/simulate", content=iter([b"a" * 8192, b"b" * 8193])).status_code == 413


def test_busy_optimizer_and_storage_pressure(client, monkeypatch):
    with app.state.optimization_slot:
        assert client.post("/optimize", headers=AUTH, json=CURRENT).status_code == 429
    assert client.get("/ready").status_code == 200
    monkeypatch.setattr(app.state.feedback_store, "MAX_ROWS", 0)
    assert client.post("/predict", headers=AUTH, json=PREDICT).status_code == 503
    assert client.get("/ready").status_code == 503
    assert client.get("/health").status_code == 200
