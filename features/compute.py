from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import pandas as pd


@dataclass
class FeatureComputer:
    """
    Reusable feature construction for training and online inference.
    Aligns with DatasetSchema training columns (Task_Name, Duration_Hours, Error_Rate).
    """

    feature_columns: tuple[str, ...] = ("Duration_Hours", "Error_Rate", "Task_Name")

    def row_to_frame(self, task_name: str, duration_hours: float, error_rate: float) -> pd.DataFrame:
        return pd.DataFrame(
            [[duration_hours, error_rate, task_name]],
            columns=list(self.feature_columns),
        )

    def materialize_batch(self, rows: List[Dict[str, Any]]) -> pd.DataFrame:
        records = []
        for r in rows:
            records.append(
                {
                    "Duration_Hours": float(r["duration_hours"]),
                    "Error_Rate": float(r["error_rate"]),
                    "Task_Name": str(r["task_name"]),
                }
            )
        return pd.DataFrame.from_records(records)
