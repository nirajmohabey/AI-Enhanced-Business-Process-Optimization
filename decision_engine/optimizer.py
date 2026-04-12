from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from decision_engine.business_metrics import BusinessMetricsCalculator
from features.compute import FeatureComputer
from models.inference import ModelBundle


class ProcessOptimizer:
    """
    Bounded grid search over duration/error to minimize cost or hit a target cost band.
    """

    def __init__(self, bundle: ModelBundle, hourly_value_usd: float = 85.0):
        self.bundle = bundle
        self.computer = FeatureComputer()
        self.metrics = BusinessMetricsCalculator(hourly_value_usd=hourly_value_usd)

    def _predict(self, task_name: str, d: float, e: float) -> float:
        X = self.computer.row_to_frame(task_name, d, e)
        return float(self.bundle.predict_primary(X)[0])

    def minimize_cost(
        self,
        task_name: str,
        duration_bounds: Tuple[float, float] = (1.0, 24.0),
        error_bounds: Tuple[float, float] = (0.0, 15.0),
        grid_d: int = 36,
        grid_e: int = 16,
    ) -> Dict[str, Any]:
        d_vals = np.linspace(duration_bounds[0], duration_bounds[1], grid_d)
        e_vals = np.linspace(error_bounds[0], error_bounds[1], grid_e)
        best = None
        for d in d_vals:
            for e in e_vals:
                p = self._predict(task_name, float(d), float(e))
                if best is None or p < best[0]:
                    best = (p, float(d), float(e))
        assert best is not None
        pred, d_opt, e_opt = best
        # Reference "unoptimized" corner of feasible region (defensible demo default).
        ref_d = float(duration_bounds[1])
        ref_e = float((error_bounds[0] + error_bounds[1]) / 2.0)
        base_p = self._predict(task_name, ref_d, ref_e)
        business_metrics = self.metrics.compute(
            baseline_cost=base_p,
            scenario_cost=pred,
            baseline_duration_hours=ref_d,
            scenario_duration_hours=d_opt,
            baseline_error_rate=ref_e,
            scenario_error_rate=e_opt,
        )
        return {
            "objective": "minimize_predicted_cost",
            "task_name": task_name,
            "reference_state": {
                "duration_hours": round(ref_d, 2),
                "error_rate": round(ref_e, 2),
                "predicted_cost": round(base_p, 2),
            },
            "recommended_duration_hours": round(d_opt, 2),
            "recommended_error_rate": round(e_opt, 2),
            "predicted_cost_at_recommendation": round(pred, 2),
            "business_metrics": business_metrics,
        }

    def target_cost(
        self,
        task_name: str,
        target_cost: float,
        current_duration: float,
        current_error: float,
        tolerance_pct: float = 8.0,
        duration_bounds: Tuple[float, float] = (1.0, 24.0),
        error_bounds: Tuple[float, float] = (0.0, 15.0),
        grid_d: int = 40,
        grid_e: int = 20,
    ) -> Dict[str, Any]:
        d_vals = np.linspace(duration_bounds[0], duration_bounds[1], grid_d)
        e_vals = np.linspace(error_bounds[0], error_bounds[1], grid_e)
        tol = max(target_cost * (tolerance_pct / 100.0), 1.0)
        best: dict | None = None
        for d in d_vals:
            for e in e_vals:
                p = self._predict(task_name, float(d), float(e))
                gap = abs(p - target_cost)
                dist_move = abs(float(d) - current_duration) + abs(float(e) - current_error)
                score = (gap, dist_move)
                if best is None or score < best["score"]:
                    best = {"score": score, "d": float(d), "e": float(e), "p": float(p)}
        assert best is not None
        d_opt = best["d"]
        e_opt = best["e"]
        p_opt = best["p"]
        base_p = self._predict(task_name, current_duration, current_error)
        biz = self.metrics.compute(
            baseline_cost=base_p,
            scenario_cost=p_opt,
            baseline_duration_hours=current_duration,
            scenario_duration_hours=d_opt,
            baseline_error_rate=current_error,
            scenario_error_rate=e_opt,
        )
        return {
            "objective": "match_target_cost",
            "task_name": task_name,
            "target_cost": target_cost,
            "tolerance_usd": round(tol, 2),
            "current": {
                "duration_hours": current_duration,
                "error_rate": current_error,
                "predicted_cost": round(base_p, 2),
            },
            "recommended": {
                "duration_hours": round(d_opt, 2),
                "error_rate": round(e_opt, 2),
                "predicted_cost": round(p_opt, 2),
            },
            "gap_to_target": round(abs(p_opt - target_cost), 2),
            "business_metrics": biz,
        }
