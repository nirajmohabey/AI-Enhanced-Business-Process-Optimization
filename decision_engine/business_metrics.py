from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


DISCLAIMER_MODELED = (
    "Modeled projections for decision support—not audited financials or guaranteed outcomes."
)

KPI_SUMMARY = (
    "Cost: (baseline_cost - scenario_cost) / baseline_cost. "
    "Efficiency: (baseline_duration - scenario_duration) / baseline_duration. "
    "Throughput: (T_baseline / T_scenario - 1) as cycle-time proxy. "
    "Labor value: hours_saved × hourly_value_usd. "
    "Error: reduction in error rate vs baseline scenario."
)


@dataclass
class BusinessMetricsCalculator:
    """
    Single source of truth for modeled KPIs used by predict, simulate, and optimize.

    Definitions (consistent everywhere):
    - modeled_cost_reduction_pct: (baseline_cost - scenario_cost) / baseline_cost × 100
    - modeled_efficiency_gain_pct: (baseline_duration - scenario_duration) / baseline_duration × 100
    - modeled_throughput_improvement_pct: (T_baseline / T_scenario - 1) × 100 (cycle-time proxy)
    - modeled_labor_value_usd: hours_saved × hourly_value_usd
    - modeled_error_reduction_pct: reduction in error rate vs baseline scenario
    """

    hourly_value_usd: float = 85.0

    def compute(
        self,
        baseline_cost: float,
        scenario_cost: float,
        baseline_duration_hours: float,
        scenario_duration_hours: float,
        baseline_error_rate: float,
        scenario_error_rate: float,
    ) -> Dict[str, Any]:
        baseline_cost = float(baseline_cost)
        scenario_cost = float(scenario_cost)
        cost_delta = baseline_cost - scenario_cost
        cost_reduction_pct = (
            float(100.0 * cost_delta / baseline_cost) if baseline_cost > 0 else 0.0
        )

        hours_saved = float(baseline_duration_hours - scenario_duration_hours)
        efficiency_gain_pct = (
            float(100.0 * hours_saved / baseline_duration_hours)
            if baseline_duration_hours > 0
            else 0.0
        )
        modeled_value_usd = hours_saved * self.hourly_value_usd

        if baseline_duration_hours > 0 and scenario_duration_hours > 0:
            throughput_improvement_pct = float(
                100.0 * (baseline_duration_hours / scenario_duration_hours - 1.0)
            )
        else:
            throughput_improvement_pct = 0.0

        error_reduction_pct = (
            float(
                100.0
                * (baseline_error_rate - scenario_error_rate)
                / max(baseline_error_rate, 1e-6)
            )
            if baseline_error_rate > 0
            else 0.0
        )

        return {
            "modeled_cost_reduction_pct": round(cost_reduction_pct, 2),
            "modeled_efficiency_gain_pct": round(efficiency_gain_pct, 2),
            "modeled_hours_saved": round(hours_saved, 2),
            "modeled_labor_value_usd": round(modeled_value_usd, 2),
            "modeled_throughput_improvement_pct": round(throughput_improvement_pct, 2),
            "modeled_error_reduction_pct": round(error_reduction_pct, 2),
            "assumptions": {
                "hourly_value_usd": self.hourly_value_usd,
                "throughput_proxy": "relative_cycle_time_baseline_vs_scenario",
            },
            "disclaimer": DISCLAIMER_MODELED,
        }

    def compare_models_same_inputs(
        self,
        linear_baseline_cost: float,
        primary_cost: float,
        duration_hours: float,
        error_rate: float,
    ) -> Dict[str, Any]:
        """
        At a fixed operating point: interpret linear vs primary as two cost models.
        Duration/error unchanged → efficiency & throughput deltas are zero;
        cost_reduction_pct reflects primary vs linear estimate.
        """
        return self.compute(
            baseline_cost=linear_baseline_cost,
            scenario_cost=primary_cost,
            baseline_duration_hours=duration_hours,
            scenario_duration_hours=duration_hours,
            baseline_error_rate=error_rate,
            scenario_error_rate=error_rate,
        )
