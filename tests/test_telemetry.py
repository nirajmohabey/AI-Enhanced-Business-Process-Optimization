from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3

import pytest

from monitoring.drift import DriftDetector
from monitoring.feedback_store import FeedbackStore, StorageUnavailable


SAMPLE = dict(task_name="Assembly", duration_hours=2, error_rate=2, predicted_cost=100, model="test")


def test_atomic_feedback_and_concurrent_predictions(tmp_path):
    store = FeedbackStore(tmp_path / "test.sqlite3")
    pid = store.append_prediction(SAMPLE, "account")
    other = FeedbackStore(store.path)

    def concurrent_work(i):
        if i % 2:
            return other.attach_actual(pid, 101, "account")
        store.append_prediction(SAMPLE, "account")
        return False

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(concurrent_work, range(20))) == 1
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT COUNT(*), COUNT(actual_cost) FROM predictions").fetchone() == (11, 1)


def test_retention_row_and_byte_limits(tmp_path, monkeypatch):
    store = FeedbackStore(tmp_path / "test.sqlite3")
    monkeypatch.setattr(store, "MAX_ROWS", 1)
    old = store.append_prediction(SAMPLE, "account")
    assert not store.ready()
    with pytest.raises(StorageUnavailable):
        store.append_prediction(SAMPLE, "account")
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE predictions SET ts=0")
    assert store.ready()
    assert not store.attach_actual(old, 10, "account")
    monkeypatch.setattr(store, "MAX_BYTES", 4096)
    with pytest.raises(StorageUnavailable):
        store.append_prediction(SAMPLE, "account")


def test_drift_and_advice_require_distinct_sources(tmp_path):
    store = FeedbackStore(tmp_path / "test.sqlite3")
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps({"Duration_Hours": {"mean": 2, "std": 1}}))
    drift = DriftDetector(ref)
    for _ in range(12):
        pid = store.append_prediction(SAMPLE, "first")
        store.attach_actual(pid, 500, "first")
        drift.observe(200, 5, "first")
    assert store.feedback_mae() is None
    assert "note" in drift.status()
    for principal in ("second", "third"):
        pid = store.append_prediction(SAMPLE, principal)
        store.attach_actual(pid, 101, principal)
        drift.observe(2, 5, principal)
    assert store.feedback_mae() == 1
    assert drift.status()["drift_detected"] is False
    assert drift.status()["window_n"] == 14
