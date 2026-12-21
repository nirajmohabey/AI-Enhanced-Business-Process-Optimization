from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


@dataclass
class ModelBundle:
    primary: Pipeline
    linear: Pipeline
    manifest: Dict[str, Any]
    artifact_dir: Path

    def predict_primary(self, X: pd.DataFrame) -> Any:
        return self.primary.predict(X)

    def predict_linear(self, X: pd.DataFrame) -> Any:
        return self.linear.predict(X)


def load_bundle(artifact_dir: Path) -> ModelBundle:
    artifact_dir = Path(artifact_dir)
    manifest_path = artifact_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No manifest at {manifest_path}. Run: python scripts/train_all.py"
        )
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    primary_name = manifest.get("primary_model", "random_forest")
    primary_path = artifact_dir / f"{primary_name}_pipeline.joblib"
    linear_path = artifact_dir / "linear_regression_pipeline.joblib"

    if not primary_path.exists():
        raise FileNotFoundError(f"Missing model artifact: {primary_path}")
    primary = joblib.load(primary_path)
    if "reg__n_jobs" in primary.get_params():
        primary.set_params(reg__n_jobs=1)
    linear = joblib.load(linear_path) if linear_path.exists() else primary

    logger.info("Loaded model bundle; primary=%s", primary_name)
    return ModelBundle(primary=primary, linear=linear, manifest=manifest, artifact_dir=artifact_dir)


def load_reference_stats(artifact_dir: Path) -> Optional[Dict[str, Any]]:
    path = Path(artifact_dir) / "reference_stats.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)
