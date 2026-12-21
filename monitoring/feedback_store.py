from __future__ import annotations

from contextlib import closing, contextmanager
import math
from pathlib import Path
import shutil
import sqlite3
from statistics import median
import time
from typing import Any
import uuid


class StorageUnavailable(Exception):
    """Telemetry cannot safely accept new records."""


class FeedbackStore:
    RETENTION_SECONDS = 30 * 86400
    MAX_ROWS = 10_000
    MAX_BYTES = 16 * 1024 * 1024
    WINDOW = 1000

    def __init__(self, predictions_path: Path):
        self.path = Path(predictions_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id TEXT PRIMARY KEY,
                    principal TEXT NOT NULL,
                    ts REAL NOT NULL,
                    task_name TEXT NOT NULL,
                    duration_hours REAL NOT NULL,
                    error_rate REAL NOT NULL,
                    predicted_cost REAL NOT NULL,
                    model TEXT NOT NULL,
                    actual_cost REAL CHECK (actual_cost BETWEEN 0 AND 1000000),
                    feedback_ts REAL
                );
                CREATE INDEX IF NOT EXISTS expiry ON predictions(ts);
                CREATE INDEX IF NOT EXISTS recent_feedback ON predictions(feedback_ts)
                    WHERE feedback_ts IS NOT NULL;
                CREATE TABLE IF NOT EXISTS usage (id INTEGER PRIMARY KEY, rows INTEGER NOT NULL);
                INSERT OR IGNORE INTO usage VALUES(1, 0);
                CREATE TRIGGER IF NOT EXISTS increment_rows AFTER INSERT ON predictions
                    BEGIN UPDATE usage SET rows = rows + 1 WHERE id = 1; END;
                CREATE TRIGGER IF NOT EXISTS decrement_rows AFTER DELETE ON predictions
                    BEGIN UPDATE usage SET rows = rows - 1 WHERE id = 1; END;
            """)

    @contextmanager
    def _connection(self):
        try:
            with closing(sqlite3.connect(self.path, timeout=2)) as db, db:
                size = db.execute("PRAGMA page_size").fetchone()[0]
                db.execute(f"PRAGMA max_page_count={self.MAX_BYTES // size}")
                yield db
        except (sqlite3.Error, OSError) as exc:
            raise StorageUnavailable from exc

    def _check_capacity(self, db):
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM predictions WHERE ts < ?", (time.time() - self.RETENTION_SECONDS,))
        rows = db.execute("SELECT rows FROM usage WHERE id=1").fetchone()[0]
        pages = db.execute("PRAGMA page_count").fetchone()[0]
        free = db.execute("PRAGMA freelist_count").fetchone()[0]
        size = db.execute("PRAGMA page_size").fetchone()[0]
        if (rows >= self.MAX_ROWS or (pages - free + 8) * size >= self.MAX_BYTES
                or shutil.disk_usage(self.path.parent).free < self.MAX_BYTES):
            raise StorageUnavailable

    def ready(self) -> bool:
        try:
            with self._connection() as db:
                self._check_capacity(db)
            return True
        except StorageUnavailable:
            return False

    def append_prediction(self, record: dict[str, Any], principal: str) -> str:
        pid = str(uuid.uuid4())
        with self._connection() as db:
            self._check_capacity(db)
            db.execute("""
                INSERT INTO predictions
                    (prediction_id, principal, ts, task_name, duration_hours,
                     error_rate, predicted_cost, model)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (pid, principal, time.time(), record["task_name"], record["duration_hours"],
                  record["error_rate"], record["predicted_cost"], record["model"]))
        return pid

    def attach_actual(self, prediction_id: str, actual_cost: float, principal: str) -> bool:
        if not math.isfinite(actual_cost) or not 0 <= actual_cost <= 1_000_000:
            raise ValueError("Invalid actual cost")
        now = time.time()
        with self._connection() as db:
            updated = db.execute("""
                UPDATE predictions SET actual_cost=?, feedback_ts=?
                WHERE prediction_id=? AND principal=? AND actual_cost IS NULL AND ts >= ?
            """, (actual_cost, now, prediction_id, principal, now - self.RETENTION_SECONDS))
            return updated.rowcount == 1

    def feedback_mae(self, min_samples: int = 5) -> float | None:
        with self._connection() as db:
            sources = db.execute("""
                SELECT COUNT(*), AVG(ABS(actual_cost - predicted_cost))
                FROM (
                    SELECT principal, actual_cost, predicted_cost FROM predictions
                    WHERE feedback_ts IS NOT NULL AND ts >= ?
                    ORDER BY feedback_ts DESC LIMIT ?
                ) GROUP BY principal
            """, (time.time() - self.RETENTION_SECONDS, self.WINDOW)).fetchall()
        if len(sources) < 3 or sum(count for count, _ in sources) < min_samples:
            return None
        return median(error for _, error in sources)
