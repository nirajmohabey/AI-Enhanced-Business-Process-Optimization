from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import Request

if TYPE_CHECKING:
    from decision_engine.optimizer import ProcessOptimizer
    from decision_engine.simulator import ScenarioSimulator
    from monitoring.feedback_store import FeedbackStore


def require_predict_stack(request: Request):
    from fastapi import HTTPException

    st = request.app.state
    if getattr(st, "bundle", None) is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts not loaded. Run: python scripts/train_all.py",
        )
    for name in ("feedback_store", "drift_detector", "rec_engine"):
        if getattr(st, name, None) is None:
            raise HTTPException(
                status_code=503,
                detail=f"Service incomplete (missing: {name}).",
            )
    return st


def require_simulator(request: Request) -> "ScenarioSimulator":
    s = getattr(request.app.state, "simulator", None)
    if s is None:
        from fastapi import HTTPException

        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run: python scripts/train_all.py",
        )
    return s


def require_optimizer(request: Request) -> "ProcessOptimizer":
    o = getattr(request.app.state, "optimizer", None)
    if o is None:
        from fastapi import HTTPException

        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run: python scripts/train_all.py",
        )
    return o


def require_feedback_store(request: Request) -> "FeedbackStore":
    fs = getattr(request.app.state, "feedback_store", None)
    if fs is None:
        from fastapi import HTTPException

        raise HTTPException(status_code=503, detail="Feedback store not initialized.")
    return fs


def require_metrics_stack(request: Request):
    from fastapi import HTTPException

    st = request.app.state
    if getattr(st, "bundle", None) is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts not loaded. Run: python scripts/train_all.py",
        )
    for name in ("feedback_store", "retrain_advisor", "drift_detector"):
        if getattr(st, name, None) is None:
            raise HTTPException(status_code=503, detail="System not fully initialized.")
    return st
