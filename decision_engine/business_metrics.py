from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


DISCLAIMER_MODELED = (
    "Modeled projections for decision support—not audited financials or guaranteed outcomes."
)

KPI_SUMMARY = (
    "Cost: (baseline_cost - scenario_cost) / baseline_cost. "
    "Efficiency: (baseline_duration - scenario_duration) / baseline_duration. "
    "Throughput: (T_baseline / T_scenario - 1) as cycle-time proxy. "
    "Labor value: hours_saved × hourly_value_usd. "
    "Error: relative reduction in error rate vs baseline, plus the change in percentage points. "
    "A relative change is null when its baseline is zero."
)


def _pct_of(change: float, baseline: float) -> Optional[float]:
    return round(100.0 * float(change) / float(baseline), 2) if baseline > 0 else None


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
    - modeled_error_change_points: scenario minus baseline error rate, in percentage points

    A percentage is None when its baseline is zero or negative, because a relative
    change is undefined there. Absolute changes are always reported.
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
        hours_saved = float(baseline_duration_hours - scenario_duration_hours)
        modeled_value_usd = hours_saved * self.hourly_value_usd

        throughput_improvement_pct = None
        if baseline_duration_hours > 0 and scenario_duration_hours > 0:
            throughput_improvement_pct = round(
                100.0 * (baseline_duration_hours / scenario_duration_hours - 1.0), 2
            )

        return {
            "modeled_cost_reduction_pct": _pct_of(cost_delta, baseline_cost),
            "modeled_efficiency_gain_pct": _pct_of(hours_saved, baseline_duration_hours),
            "modeled_hours_saved": round(hours_saved, 2),
            "modeled_labor_value_usd": round(modeled_value_usd, 2),
            "modeled_throughput_improvement_pct": throughput_improvement_pct,
            "modeled_error_reduction_pct": _pct_of(
                baseline_error_rate - scenario_error_rate, baseline_error_rate
            ),
            "modeled_error_change_points": round(
                float(scenario_error_rate - baseline_error_rate), 2
            ),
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
