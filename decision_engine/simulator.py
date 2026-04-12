from __future__ import annotations

from typing import Any, Dict, List

from decision_engine.business_metrics import BusinessMetricsCalculator
from features.compute import FeatureComputer
from models.inference import ModelBundle


class ScenarioSimulator:
    def __init__(self, bundle: ModelBundle, hourly_value_usd: float = 85.0):
        self.bundle = bundle
        self.computer = FeatureComputer()
        self.metrics = BusinessMetricsCalculator(hourly_value_usd=hourly_value_usd)

    def simulate(
        self,
        task_name: str,
        baseline_duration_hours: float,
        baseline_error_rate: float,
        scenarios: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        X0 = self.computer.row_to_frame(task_name, baseline_duration_hours, baseline_error_rate)
        base_primary = float(self.bundle.predict_primary(X0)[0])
        base_linear = float(self.bundle.predict_linear(X0)[0])

        results = []
        for sc in scenarios:
            d = float(sc.get("duration_hours", baseline_duration_hours))
            e = float(sc.get("error_rate", baseline_error_rate))
            Xi = self.computer.row_to_frame(task_name, d, e)
            pred_p = float(self.bundle.predict_primary(Xi)[0])
            pred_l = float(self.bundle.predict_linear(Xi)[0])
            biz = self.metrics.compute(
                baseline_cost=base_primary,
                scenario_cost=pred_p,
                baseline_duration_hours=baseline_duration_hours,
                scenario_duration_hours=d,
                baseline_error_rate=baseline_error_rate,
                scenario_error_rate=e,
            )
            results.append(
                {
                    "duration_hours": d,
                    "error_rate": e,
                    "predicted_cost_primary": pred_p,
                    "predicted_cost_baseline_linear": pred_l,
                    "delta_vs_baseline_primary": round(pred_p - base_primary, 2),
                    "business_metrics": biz,
                }
            )

        return {
            "task_name": task_name,
            "baseline": {
                "duration_hours": baseline_duration_hours,
                "error_rate": baseline_error_rate,
                "predicted_cost_primary": base_primary,
                "predicted_cost_linear_baseline": base_linear,
            },
            "scenarios": results,
        }
