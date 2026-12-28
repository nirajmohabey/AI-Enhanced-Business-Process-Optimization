from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from decision_engine.business_metrics import BusinessMetricsCalculator
from features.compute import FeatureComputer
from models.inference import ModelBundle


class ProcessOptimizer:
    """
    Bounded grid search over duration/error to minimize cost or hit a target cost band.

    target_cost always returns the closest point found. Check target_met before
    acting on it: when False, no searched point is within the tolerance.
    """

    def __init__(self, bundle: ModelBundle, hourly_value_usd: float = 85.0):
        self.bundle = bundle
        self.computer = FeatureComputer()
        self.metrics = BusinessMetricsCalculator(hourly_value_usd=hourly_value_usd)

    @staticmethod
    def _check_bounds(duration_bounds, error_bounds):
        if not 0 < duration_bounds[0] <= duration_bounds[1]:
            raise ValueError("Duration bounds must be positive and in ascending order")
        if not 0 <= error_bounds[0] <= error_bounds[1] <= 100:
            raise ValueError("Error bounds must be ascending within 0 to 100")

    def _grid(self, task_name, d_vals, e_vals, ref_d, ref_e):
        # Preserve duration-major ordering for ties. Include the reference
        # in this same call, but exclude it from the candidate search.
        points = [(float(d), float(e)) for d in d_vals for e in e_vals]
        rows = [
            {"task_name": task_name, "duration_hours": d, "error_rate": e}
            for d, e in [*points, (ref_d, ref_e)]
        ]
        predictions = self.bundle.predict_primary(self.computer.materialize_batch(rows))
        return points, predictions[:-1], float(predictions[-1])

    def minimize_cost(
        self,
        task_name: str,
        duration_bounds: Tuple[float, float] = (1.0, 24.0),
        error_bounds: Tuple[float, float] = (0.0, 15.0),
        grid_d: int = 36,
        grid_e: int = 16,
    ) -> Dict[str, Any]:
        self._check_bounds(duration_bounds, error_bounds)
        d_vals = np.linspace(duration_bounds[0], duration_bounds[1], grid_d)
        e_vals = np.linspace(error_bounds[0], error_bounds[1], grid_e)
        # Reference "unoptimized" corner of feasible region (defensible demo default).
        ref_d = float(duration_bounds[1])
        ref_e = float((error_bounds[0] + error_bounds[1]) / 2.0)
        points, costs, base_p = self._grid(task_name, d_vals, e_vals, ref_d, ref_e)
        index = int(np.argmin(costs))
        pred = float(costs[index])
        d_opt, e_opt = points[index]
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
        self._check_bounds(duration_bounds, error_bounds)
        d_vals = np.linspace(duration_bounds[0], duration_bounds[1], grid_d)
        e_vals = np.linspace(error_bounds[0], error_bounds[1], grid_e)
        tol = max(target_cost * (tolerance_pct / 100.0), 1.0)
        points, costs, base_p = self._grid(task_name, d_vals, e_vals, current_duration, current_error)
        index = min(range(len(points)), key=lambda i: (
            abs(float(costs[i]) - target_cost),
            abs(points[i][0] - current_duration) + abs(points[i][1] - current_error),
        ))
        d_opt, e_opt = points[index]
        p_opt = float(costs[index])
        biz = self.metrics.compute(
            baseline_cost=base_p,
            scenario_cost=p_opt,
            baseline_duration_hours=current_duration,
            scenario_duration_hours=d_opt,
            baseline_error_rate=current_error,
            scenario_error_rate=e_opt,
        )
        gap = abs(p_opt - target_cost)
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
            "gap_to_target": round(gap, 2),
            "target_met": gap <= tol,
            "searched_cost_range": {
                "min": round(float(np.min(costs)), 2),
                "max": round(float(np.max(costs)), 2),
            },
            "business_metrics": biz,
        }
