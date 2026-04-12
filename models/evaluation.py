from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline


@dataclass
class EvalReport:
    mae: float
    rmse: float
    r2: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def evaluate_regressor(y_true: np.ndarray, y_pred: np.ndarray) -> EvalReport:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    r2 = float(r2_score(y_true, y_pred))
    return EvalReport(mae=mae, rmse=rmse, r2=r2)


def top_permutation_importance(
    pipeline: Pipeline,
    X_val,
    y_val,
    feature_names: list[str],
    n_repeats: int = 8,
    random_state: int = 42,
    top_k: int = 12,
) -> list[dict[str, Any]]:
    """
    Permutation importance on held-out data (model-agnostic, works with pipelines).
    """
    result = permutation_importance(
        pipeline,
        X_val,
        y_val,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    order = np.argsort(-result.importances_mean)
    out: list[dict[str, Any]] = []
    for idx in order[:top_k]:
        i = int(idx)
        fname = feature_names[i] if i < len(feature_names) else f"feature_{i}"
        out.append(
            {
                "feature": fname,
                "importance_mean": float(result.importances_mean[i]),
                "importance_std": float(result.importances_std[i]),
            }
        )
    return out
