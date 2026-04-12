from __future__ import annotations

from typing import Any, Dict, List, Optional


class StructuredRecommendationEngine:
    """
    Deterministic, auditable recommendations (not free-form LLM text).
    """

    def __init__(self, reference_stats: Optional[Dict[str, Any]] = None):
        self.reference_stats = reference_stats or {}

    def recommend(
        self,
        task_name: str,
        duration_hours: float,
        error_rate: float,
        predicted_cost: float,
        linear_baseline_cost: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        recs: List[Dict[str, Any]] = []
        dur_mean = float(self.reference_stats.get("Duration_Hours", {}).get("mean", 10))
        err_mean = float(self.reference_stats.get("Error_Rate", {}).get("mean", 5))

        if error_rate >= err_mean * 1.15:
            est = predicted_cost * min(0.12 + (error_rate - err_mean) / 100.0, 0.25)
            recs.append(
                {
                    "id": "reduce_error_rate",
                    "title": "Stabilize quality upstream",
                    "rationale": (
                        f"Error rate ({error_rate:.1f}%) is elevated vs training cohort mean "
                        f"({err_mean:.1f}%). Rework drives non-linear cost."
                    ),
                    "actions": [
                        "Add definition-of-done checks before handoff",
                        "Instrument first-pass yield by task",
                    ],
                    "estimated_impact_usd": round(est, 2),
                    "priority": "high",
                    "confidence": 0.72,
                }
            )

        if duration_hours >= dur_mean * 1.2:
            est = predicted_cost * min(0.08 + (duration_hours - dur_mean) / 200.0, 0.2)
            recs.append(
                {
                    "id": "compress_cycle_time",
                    "title": "Reduce cycle time via parallelization or automation",
                    "rationale": (
                        f"Duration ({duration_hours:.1f}h) exceeds cohort mean ({dur_mean:.1f}h); "
                        "labor and coordination costs scale with lead time."
                    ),
                    "actions": [
                        "Identify serial steps that can run in parallel",
                        "Automate data entry / validation where repetitive",
                    ],
                    "estimated_impact_usd": round(est, 2),
                    "priority": "medium",
                    "confidence": 0.65,
                }
            )

        if linear_baseline_cost is not None and predicted_cost > linear_baseline_cost * 1.08:
            gap = predicted_cost - linear_baseline_cost
            recs.append(
                {
                    "id": "nonlinear_cost_structure",
                    "title": "Investigate nonlinear cost drivers",
                    "rationale": (
                        "Primary model predicts materially above linear baseline, suggesting "
                        "interaction effects (e.g., task × rework × duration)."
                    ),
                    "actions": [
                        "Segment costs by task and department in the warehouse",
                        "Review outliers and manual overrides in cost allocation",
                    ],
                    "estimated_impact_usd": round(max(gap * 0.15, 50.0), 2),
                    "priority": "medium",
                    "confidence": 0.55,
                }
            )

        recs.append(
            {
                "id": "continuous_feedback",
                "title": "Close the loop with actuals",
                "rationale": (
                    "Submit realized cost via /feedback to tighten monitoring MAE and drift signals."
                ),
                "actions": ["POST /feedback with prediction_id after books close"],
                "estimated_impact_usd": 0.0,
                "priority": "low",
                "confidence": 0.9,
            }
        )

        return recs
