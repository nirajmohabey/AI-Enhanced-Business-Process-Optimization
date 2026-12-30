from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional


class StructuredRecommendationEngine:
    """
    Deterministic, auditable recommendations (not free-form LLM text).

    A saving is the model's own cost difference between the current state and the
    training average. It is None when the model found no effect for that input.
    """

    def __init__(
        self,
        reference_stats: Optional[Dict[str, Any]] = None,
        feature_importance: Optional[List[Dict[str, Any]]] = None,
    ):
        self.reference_stats = reference_stats or {}
        self.importance = {row["feature"]: row for row in feature_importance or []}

    def _has_effect(self, feature: str) -> bool:
        """An input counts only when shuffling it clearly hurts the model."""
        row = self.importance.get(feature)
        return bool(row) and row["importance_mean"] > 2 * row["importance_std"]

    def _saving(
        self,
        feature: str,
        predicted_cost: float,
        cost_at: Optional[Callable[[float, float], float]],
        duration_hours: float,
        error_rate: float,
    ) -> Optional[float]:
        if cost_at is None or not self._has_effect(feature):
            return None
        saving = predicted_cost - float(cost_at(duration_hours, error_rate))
        return round(saving, 2) if saving > 0 else None

    def recommend(
        self,
        task_name: str,
        duration_hours: float,
        error_rate: float,
        predicted_cost: float,
        linear_baseline_cost: Optional[float] = None,
        cost_at: Optional[Callable[[float, float], float]] = None,
    ) -> List[Dict[str, Any]]:
        recs: List[Dict[str, Any]] = []
        dur_mean = float(self.reference_stats.get("Duration_Hours", {}).get("mean", 10))
        err_mean = float(self.reference_stats.get("Error_Rate", {}).get("mean", 5))

        if error_rate >= err_mean * 1.15:
            est = self._saving("Error_Rate", predicted_cost, cost_at, duration_hours, err_mean)
            recs.append(
                {
                    "id": "reduce_error_rate",
                    "title": "Stabilize quality upstream",
                    "rationale": (
                        f"Error rate ({error_rate:.1f}%) is elevated vs training cohort mean "
                        f"({err_mean:.1f}%). "
                        + (
                            "The saving is the model's cost difference at the mean error rate."
                            if est is not None
                            else "This model found no link between error rate and cost, so no saving is given."
                        )
                    ),
                    "actions": [
                        "Add definition-of-done checks before handoff",
                        "Instrument first-pass yield by task",
                    ],
                    "estimated_impact_usd": est,
                    "priority": "high" if est is not None else "low",
                }
            )

        if duration_hours >= dur_mean * 1.2:
            est = self._saving("Duration_Hours", predicted_cost, cost_at, dur_mean, error_rate)
            recs.append(
                {
                    "id": "compress_cycle_time",
                    "title": "Reduce cycle time via parallelization or automation",
                    "rationale": (
                        f"Duration ({duration_hours:.1f}h) exceeds cohort mean ({dur_mean:.1f}h); "
                        + (
                            "the saving is the model's cost difference at the mean duration."
                            if est is not None
                            else "this model gives no saving for a shorter duration."
                        )
                    ),
                    "actions": [
                        "Identify serial steps that can run in parallel",
                        "Automate data entry / validation where repetitive",
                    ],
                    "estimated_impact_usd": est,
                    "priority": "medium" if est is not None else "low",
                }
            )

        if linear_baseline_cost is not None and predicted_cost > linear_baseline_cost * 1.08:
            recs.append(
                {
                    "id": "model_disagreement",
                    "title": "Check why the two models disagree",
                    "rationale": (
                        "The primary model predicts at least 8% more than the linear baseline. "
                        "This can be a real interaction or model noise, so no saving is given."
                    ),
                    "actions": [
                        "Segment costs by task and department in the warehouse",
                        "Review outliers and manual overrides in cost allocation",
                    ],
                    "estimated_impact_usd": None,
                    "priority": "low",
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
                "estimated_impact_usd": None,
                "priority": "low",
            }
        )

        return recs
