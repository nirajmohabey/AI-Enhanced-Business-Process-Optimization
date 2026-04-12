from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)


class FeedbackStore:
    def __init__(self, predictions_path: Path, feedback_path: Optional[Path] = None):
        self.predictions_path = Path(predictions_path)
        self.predictions_path.parent.mkdir(parents=True, exist_ok=True)

    def append_prediction(self, record: Dict[str, Any]) -> str:
        pid = str(uuid.uuid4())
        row = {
            "prediction_id": pid,
            "ts": datetime.now(timezone.utc).isoformat(),
            **record,
            "actual_cost": None,
            "feedback_ts": None,
        }
        with open(self.predictions_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return pid

    def iter_predictions(self) -> Iterator[Dict[str, Any]]:
        if not self.predictions_path.exists():
            yield from ()
            return
        with open(self.predictions_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)

    def attach_actual(self, prediction_id: str, actual_cost: float) -> bool:
        lines: List[Dict[str, Any]] = []
        found = False
        for row in self.iter_predictions():
            if row.get("prediction_id") == prediction_id:
                row["actual_cost"] = float(actual_cost)
                row["feedback_ts"] = datetime.now(timezone.utc).isoformat()
                found = True
            lines.append(row)
        if not found:
            logger.warning("prediction_id not found for feedback: %s", prediction_id)
            return False
        with open(self.predictions_path, "w", encoding="utf-8") as f:
            for row in lines:
                f.write(json.dumps(row) + "\n")
        return True

    def feedback_mae(self, min_samples: int = 5) -> Optional[float]:
        errs: List[float] = []
        for row in self.iter_predictions():
            if row.get("actual_cost") is None:
                continue
            errs.append(abs(float(row["actual_cost"]) - float(row["predicted_cost"])))
        if len(errs) < min_samples:
            return None
        return float(sum(errs) / len(errs))
