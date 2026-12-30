from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from features.store import FeatureStore
from models.evaluation import evaluate_regressor, top_permutation_importance

logger = logging.getLogger("bpo.training")

try:
    from xgboost import XGBRegressor

    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", ["Duration_Hours", "Error_Rate"]),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=100),
                ["Task_Name"],
            ),
        ]
    )


def _make_pipeline(estimator) -> Pipeline:
    return Pipeline([("prep", _build_preprocessor()), ("reg", estimator)])


def run_training(
    raw_csv: Path,
    artifact_dir: Path,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    artifact_dir.mkdir(parents=True, exist_ok=True)

    store = FeatureStore(raw_csv=raw_csv)
    df = store.load_training_features()
    X = df[["Duration_Hours", "Error_Rate", "Task_Name"]]
    y = df["Cost_USD"].values

    # Test rows are set aside first. Validation rows, taken from the rest, choose the model.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=val_size, random_state=random_state
    )

    estimators: Dict[str, Any] = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=200, max_depth=16, random_state=random_state, n_jobs=1
        ),
    }
    if _HAS_XGB:
        estimators["xgboost"] = XGBRegressor(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=random_state,
            n_jobs=1,
            verbosity=0,
        )

    metrics_validation: Dict[str, Any] = {}
    for name, estimator in estimators.items():
        candidate = _make_pipeline(clone(estimator)).fit(X_train, y_train)
        metrics_validation[name] = evaluate_regressor(y_val, candidate.predict(X_val)).to_dict()

    # The linear model is the comparison baseline, so it is not a candidate for primary.
    primary_name = min(
        (n for n in estimators if n != "linear_regression"),
        key=lambda n: metrics_validation[n]["mae"],
    )

    # Refit on all development rows, then open the test rows once to report every model.
    models: Dict[str, Pipeline] = {
        name: _make_pipeline(estimator).fit(X_dev, y_dev) for name, estimator in estimators.items()
    }
    metrics = {
        name: evaluate_regressor(y_test, pipe.predict(X_test)).to_dict() for name, pipe in models.items()
    }

    sub_n = min(500, len(X_test))
    importance = top_permutation_importance(
        models[primary_name], X_test.iloc[:sub_n], y_test[:sub_n], n_repeats=5, top_k=15
    )

    tc = X_dev["Task_Name"].value_counts().head(25)
    reference_stats = {
        "Duration_Hours": {
            "mean": float(X_dev["Duration_Hours"].mean()),
            "std": float(X_dev["Duration_Hours"].std() or 1.0),
            "min": float(X_dev["Duration_Hours"].min()),
            "max": float(X_dev["Duration_Hours"].max()),
        },
        "Error_Rate": {
            "mean": float(X_dev["Error_Rate"].mean()),
            "std": float(X_dev["Error_Rate"].std() or 1.0),
            "min": float(X_dev["Error_Rate"].min()),
            "max": float(X_dev["Error_Rate"].max()),
        },
        "task_counts": {str(k): int(v) for k, v in tc.items()},
    }

    for name, pipe in models.items():
        joblib.dump(pipe, artifact_dir / f"{name}_pipeline.joblib")

    manifest = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "data_source": str(raw_csv.resolve()),
        "n_rows": int(len(df)),
        "n_train": int(len(X_dev)),
        "n_selection_train": int(len(X_train)),
        "n_validation": int(len(X_val)),
        "n_test": int(len(X_test)),
        "primary_model": primary_name,
        "selection": {"metric": "mae", "split": "validation"},
        "metrics_validation": metrics_validation,
        "metrics_test": metrics,
        "feature_importance": importance[:15],
        "models_saved": list(models.keys()),
    }

    with open(artifact_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(artifact_dir / "reference_stats.json", "w", encoding="utf-8") as f:
        json.dump(reference_stats, f, indent=2)

    logger.info("Training complete. Primary model: %s", primary_name)
    return manifest
