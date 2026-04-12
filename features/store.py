from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from data_pipeline.ingestion import ingest_csv
from features.compute import FeatureComputer

logger = logging.getLogger(__name__)


class FeatureStore:
    """
    Lightweight feature-store abstraction: training snapshot on disk + online materialization.
    Production analog: offline store (files/table) + online serving path.
    """

    def __init__(self, raw_csv: Path):
        self.raw_csv = Path(raw_csv)
        self._computer = FeatureComputer()

    def load_training_features(self) -> pd.DataFrame:
        df, warnings = ingest_csv(self.raw_csv)
        for w in warnings:
            logger.warning("ingestion: %s", w)
        X = df[list(self._computer.feature_columns)].copy()
        y = df["Cost_USD"].copy()
        out = X.copy()
        out["Cost_USD"] = y
        return out

    def materialize_online(self, task_name: str, duration_hours: float, error_rate: float) -> pd.DataFrame:
        return self._computer.row_to_frame(task_name, duration_hours, error_rate)
