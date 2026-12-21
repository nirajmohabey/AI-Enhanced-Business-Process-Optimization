from __future__ import annotations

from typing import Any, Dict, Optional

from monitoring.drift import DriftDetector
from monitoring.feedback_store import FeedbackStore


class RetrainAdvisor:
    def __init__(
        self,
        store: FeedbackStore,
        drift: DriftDetector,
        test_mae_baseline: Optional[float] = None,
    ):
        self.store = store
        self.drift = drift
        self.test_mae_baseline = test_mae_baseline

    def advise(
        self,
        drift_z_threshold: float = 3.0,
        min_feedback_samples: int = 20,
        feedback_mae_ratio: float = 1.25,
    ) -> Dict[str, Any]:
        drift_status = self.drift.status(z_threshold=drift_z_threshold)
        feedback_mae = self.store.feedback_mae(min_samples=min_feedback_samples)
        reasons = []
        if drift_status.get("drift_detected"):
            reasons.append("feature_distribution_shift_vs_training_reference")
        if (
            feedback_mae is not None
            and self.test_mae_baseline
            and feedback_mae > self.test_mae_baseline * feedback_mae_ratio
        ):
            reasons.append("production_feedback_mae_exceeds_offline_baseline")

        return {
            "manual_approval_required": True,
            "retrain_recommended": bool(reasons),
            "reasons": reasons,
            "drift": drift_status,
            "feedback_mae": feedback_mae,
            "offline_test_mae_reference": self.test_mae_baseline,
        }
