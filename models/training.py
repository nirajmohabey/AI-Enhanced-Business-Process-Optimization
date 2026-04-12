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
    random_state: int = 42,
) -> Dict[str, Any]:
    artifact_dir.mkdir(parents=True, exist_ok=True)

    store = FeatureStore(raw_csv=raw_csv)
    df = store.load_training_features()
    X = df[["Duration_Hours", "Error_Rate", "Task_Name"]]
    y = df["Cost_USD"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    linear = _make_pipeline(LinearRegression())
    rf = _make_pipeline(
        RandomForestRegressor(n_estimators=200, max_depth=16, random_state=random_state, n_jobs=-1)
    )

    linear.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    models: Dict[str, Pipeline] = {"linear_regression": linear, "random_forest": rf}
    if _HAS_XGB:
        xgb = _make_pipeline(
            XGBRegressor(
                n_estimators=300,
                max_depth=8,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=random_state,
                n_jobs=-1,
                verbosity=0,
            )
        )
        xgb.fit(X_train, y_train)
        models["xgboost"] = xgb

    metrics: Dict[str, Any] = {}
    for name, pipe in models.items():
        pred = pipe.predict(X_test)
        rep = evaluate_regressor(y_test, pred)
        metrics[name] = rep.to_dict()

    advanced_candidates = [("random_forest", rf)]
    if _HAS_XGB:
        advanced_candidates.append(("xgboost", models["xgboost"]))
    primary_name, primary_pipe = min(
        advanced_candidates, key=lambda item: metrics[item[0]]["mae"]
    )

    pred_primary = primary_pipe.predict(X_test)
    fi_names = list(primary_pipe.named_steps["prep"].get_feature_names_out())
    sub_n = min(500, len(X_test))
    X_sub = X_test.iloc[:sub_n]
    y_sub = y_test[:sub_n]
    importance = top_permutation_importance(
        primary_pipe, X_sub, y_sub, fi_names, n_repeats=5, top_k=15
    )

    tc = X_train["Task_Name"].value_counts().head(25)
    reference_stats = {
        "Duration_Hours": {
            "mean": float(X_train["Duration_Hours"].mean()),
            "std": float(X_train["Duration_Hours"].std() or 1.0),
        },
        "Error_Rate": {
            "mean": float(X_train["Error_Rate"].mean()),
            "std": float(X_train["Error_Rate"].std() or 1.0),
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
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "primary_model": primary_name,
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
