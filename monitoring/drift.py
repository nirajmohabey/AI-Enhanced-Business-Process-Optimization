from __future__ import annotations

import json
import logging
from collections import defaultdict, deque
from statistics import mean, median
from threading import Lock
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

logger = logging.getLogger(__name__)


class DriftDetector:
    """
    Simple z-score drift vs training reference means (feature + volume sanity).
    """

    def __init__(self, reference_path: Path, window_size: int = 200):
        self.reference_path = Path(reference_path)
        self.window_size = window_size
        self._recent: Deque[tuple[str, float, float]] = deque(maxlen=window_size)
        self._lock = Lock()
        self._reference = self._load_reference()

    def _load_reference(self) -> Dict[str, Any]:
        if not self.reference_path.exists():
            logger.warning("No reference_stats at %s", self.reference_path)
            return {}
        with open(self.reference_path, encoding="utf-8") as f:
            return json.load(f)

    def observe(self, duration_hours: float, error_rate: float, principal: str) -> None:
        with self._lock:
            self._recent.append((principal, float(duration_hours), float(error_rate)))

    def status(self, z_threshold: float = 2.5) -> Dict[str, Any]:
        ref = self._reference
        out: Dict[str, Any] = {"drift_detected": False, "features": {}}
        with self._lock:
            recent = list(self._recent)
        durations, errors = defaultdict(list), defaultdict(list)
        for source, duration, error in recent:
            durations[source].append(duration)
            errors[source].append(error)
        if not ref or len(recent) < 10 or len(durations) < 3:
            out["note"] = "insufficient_recent_traffic_for_drift"
            return out

        def zscore(name: str, values: List[float], key: str) -> Optional[float]:
            block = ref.get(key)
            if not block:
                return None
            mu = float(block["mean"])
            sigma = float(block["std"]) or 1.0
            vmu = median(values)
            sigma_hat = max(sigma, 1e-6)
            return abs(vmu - mu) / sigma_hat

        d_vals = [mean(values) for values in durations.values()]
        e_vals = [mean(values) for values in errors.values()]
        z_d = zscore("Duration_Hours", d_vals, "Duration_Hours")
        z_e = zscore("Error_Rate", e_vals, "Error_Rate")
        if z_d is not None:
            out["features"]["duration_hours_z"] = round(z_d, 3)
            if z_d > z_threshold:
                out["drift_detected"] = True
        if z_e is not None:
            out["features"]["error_rate_z"] = round(z_e, 3)
            if z_e > z_threshold:
                out["drift_detected"] = True
        out["window_n"] = len(recent)
        return out
