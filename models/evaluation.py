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
    n_repeats: int = 8,
    random_state: int = 42,
    top_k: int = 12,
) -> list[dict[str, Any]]:
    """
    Permutation importance on held-out data (model-agnostic, works with pipelines).

    The pipeline is permuted at its input, so scores belong to the raw columns of
    X_val, not to the encoded columns inside the pipeline.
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
        out.append(
            {
                "feature": str(X_val.columns[i]),
                "importance_mean": float(result.importances_mean[i]),
                "importance_std": float(result.importances_std[i]),
            }
        )
    return out
