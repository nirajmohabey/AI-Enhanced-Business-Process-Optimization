from __future__ import annotations

import asyncio
import logging
from logging.handlers import RotatingFileHandler
from threading import BoundedSemaphore
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from api.dependencies import (
    require_feedback_store,
    require_metrics_stack,
    require_optimizer,
    require_predict_stack,
    require_simulator,
)
from api.schemas import FeedbackRequest, OptimizeRequest, PredictRequest, SimulateRequest
from api.request_limits import RequestLimits
from core.config import get_settings, load_ops_config
from decision_engine.business_metrics import KPI_SUMMARY, BusinessMetricsCalculator
from decision_engine.optimizer import ProcessOptimizer
from decision_engine.recommendations import StructuredRecommendationEngine
from decision_engine.simulator import ScenarioSimulator
from features.compute import FeatureComputer
from models.inference import load_bundle, load_reference_stats
from monitoring.drift import DriftDetector
from monitoring.feedback_store import FeedbackStore, StorageUnavailable
from monitoring.retrain import RetrainAdvisor

logger = logging.getLogger("bpo.api")


def _configure_logging(settings, app: FastAPI) -> None:
    if getattr(app.state, "_bpo_logging_configured", False):
        return
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = settings.resolved_api_log_path.resolve()
    bpo = logging.getLogger("bpo")
    bpo.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    fh = RotatingFileHandler(log_path, maxBytes=1_048_576, backupCount=3, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    bpo.addHandler(fh)
    app.state._bpo_logging_configured = True
    logger.info("File logging for logger 'bpo' at %s", log_path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    _configure_logging(settings, app)
    app.state.settings = settings
    app.state.ops_config = load_ops_config(settings.config_yaml_path)

    settings.monitoring_dir.mkdir(parents=True, exist_ok=True)
    settings.artifact_dir.mkdir(parents=True, exist_ok=True)

    try:
        app.state.bundle = load_bundle(settings.artifact_dir)
    except FileNotFoundError as e:
        logger.error("%s", e)
        app.state.bundle = None

    app.state.feedback_store = FeedbackStore(settings.resolved_predictions_log_path())
    ref_stats = load_reference_stats(settings.artifact_dir)
    app.state.drift_detector = DriftDetector(settings.artifact_dir / "reference_stats.json")

    hourly = float(app.state.ops_config.get("business", {}).get("hourly_value_usd", 85))
    b = app.state.bundle
    app.state.simulator = ScenarioSimulator(b, hourly_value_usd=hourly) if b else None
    app.state.optimizer = (
        ProcessOptimizer(b, hourly_value_usd=hourly, reference_stats=ref_stats) if b else None
    )
    app.state.optimization_slot = BoundedSemaphore(1)
    app.state.rec_engine = StructuredRecommendationEngine(
        ref_stats or {}, b.manifest.get("feature_importance") if b else None
    )

    primary = (b.manifest.get("primary_model") if b else None) or "random_forest"
    test_mae = None
    if b and b.manifest.get("metrics_test"):
        test_mae = b.manifest["metrics_test"].get(primary, {}).get("mae")
    app.state.retrain_advisor = RetrainAdvisor(
        app.state.feedback_store,
        app.state.drift_detector,
        test_mae_baseline=test_mae,
    )

    logger.info("Startup complete (model_loaded=%s)", b is not None)
    yield
    logger.info("Shutdown")


app = FastAPI(
    title="Business Process Optimization API",
    version="2.0.0",
    description="Decision intelligence API: cost prediction, simulation, optimization, monitoring.",
    lifespan=lifespan,
)

_cors = os.environ.get("BPO_CORS_ORIGINS")
if _cors is None or not str(_cors).strip():
    _allow_origins = ["*"]
else:
    _allow_origins = [x.strip() for x in str(_cors).split(",") if x.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allow_origins,
    # With "*", credentials would make every website a trusted origin.
    allow_credentials="*" not in _allow_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestLimits)


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, exc: RequestValidationError):
    return JSONResponse({"detail": "Invalid request fields"}, status_code=422)


@app.exception_handler(StorageUnavailable)
async def telemetry_unavailable(request: Request, exc: StorageUnavailable):
    return JSONResponse({"detail": "Telemetry storage unavailable"}, status_code=503)

static_dir = Path(__file__).resolve().parent / "static"
templates_dir = Path(__file__).resolve().parent / "templates"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
templates = Jinja2Templates(directory=str(templates_dir))


@app.get("/health")
def health(request: Request):
    loaded = getattr(request.app.state, "bundle", None) is not None
    return {
        "status": "ok",
        "model_loaded": loaded,
        "api_version": request.app.version,
    }


@app.get("/ready")
def ready(request: Request):
    st = request.app.state
    if st.bundle is None or not st.feedback_store.ready():
        raise HTTPException(503, "Model or telemetry capacity unavailable")
    return {"status": "ready"}


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/predict")
def predict(
    request: Request,
    body: PredictRequest,
    st: Annotated[Any, Depends(require_predict_stack)],
):
    computer = FeatureComputer()
    X = computer.row_to_frame(body.task_name, body.duration_hours, body.error_rate)
    pred_primary = float(st.bundle.predict_primary(X)[0])
    pred_linear = float(st.bundle.predict_linear(X)[0])

    recs = st.rec_engine.recommend(
        body.task_name,
        body.duration_hours,
        body.error_rate,
        pred_primary,
        linear_baseline_cost=pred_linear,
        cost_at=lambda duration, error: st.bundle.predict_primary(
            computer.row_to_frame(body.task_name, duration, error)
        )[0],
    )

    primary_name = st.bundle.manifest.get("primary_model", "random_forest")
    pid = None
    principal = request.state.principal
    if principal:
        pid = st.feedback_store.append_prediction({
            "task_name": body.task_name,
            "duration_hours": body.duration_hours,
            "error_rate": body.error_rate,
            "predicted_cost": pred_primary,
            "model": primary_name,
        }, principal)
        st.drift_detector.observe(body.duration_hours, body.error_rate, principal)

    hourly = float(st.ops_config.get("business", {}).get("hourly_value_usd", 85))
    calc = BusinessMetricsCalculator(hourly_value_usd=hourly)
    modeled_impact = calc.compare_models_same_inputs(
        linear_baseline_cost=pred_linear,
        primary_cost=pred_primary,
        duration_hours=body.duration_hours,
        error_rate=body.error_rate,
    )

    logger.info(
        "predict cost_primary=%.2f cost_linear=%.2f id=%s",
        pred_primary,
        pred_linear,
        pid,
    )

    return {
        "prediction_id": pid,
        "predicted_cost": round(pred_primary, 2),
        "baseline_linear_cost": round(pred_linear, 2),
        "primary_model": primary_name,
        "recommendations": recs,
        "modeled_business_impact": modeled_impact,
    }


@app.post("/simulate")
def simulate(
    body: SimulateRequest,
    sim: Annotated[ScenarioSimulator, Depends(require_simulator)],
):
    scenarios = [s.model_dump() for s in body.scenarios]
    return sim.simulate(
        body.task_name,
        body.baseline_duration_hours,
        body.baseline_error_rate,
        scenarios,
    )


@app.post("/optimize")
async def optimize(
    request: Request,
    body: OptimizeRequest,
    opt: Annotated[ProcessOptimizer, Depends(require_optimizer)],
):
    slot = request.app.state.optimization_slot

    def search():
        # The worker retains the slot until native model code finishes, even
        # if the caller disconnects or the response deadline expires.
        if not slot.acquire(blocking=False):
            raise HTTPException(429, "Optimization busy")
        try:
            if body.mode == "minimize_cost":
                return opt.minimize_cost(
                    body.task_name, body.current_duration_hours, body.current_error_rate,
                    max_reduction_pct=body.max_reduction_pct,
                )
            return opt.target_cost(
                body.task_name, float(body.target_cost), body.current_duration_hours,
                body.current_error_rate, tolerance_pct=body.tolerance_pct,
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        finally:
            slot.release()

    if await request.is_disconnected():
        raise HTTPException(408, "Client disconnected")
    try:
        return await asyncio.wait_for(asyncio.to_thread(search), timeout=10)
    except asyncio.TimeoutError:
        raise HTTPException(504, "Optimization timed out") from None


@app.post("/feedback")
def feedback(
    request: Request,
    body: FeedbackRequest,
    store: Annotated[FeedbackStore, Depends(require_feedback_store)],
):
    ok = store.attach_actual(str(body.prediction_id), body.actual_cost_usd, request.state.principal)
    if not ok:
        raise HTTPException(status_code=404, detail="Prediction unavailable for feedback")
    logger.info("feedback id=%s actual=%.2f", body.prediction_id, body.actual_cost_usd)
    return {"ok": True, "message": "actual_cost attached"}


@app.get("/metrics")
def metrics(st: Annotated[Any, Depends(require_metrics_stack)]):
    drift_cfg = st.ops_config.get("drift", {})
    retrain_cfg = st.ops_config.get("retrain", {})
    drift_status = st.drift_detector.status(z_threshold=float(drift_cfg.get("zscore_threshold", 2.5)))
    advice = st.retrain_advisor.advise(
        drift_z_threshold=float(retrain_cfg.get("drift_zscore_threshold", 3.0)),
        min_feedback_samples=int(retrain_cfg.get("min_feedback_samples_for_mae", 20)),
        feedback_mae_ratio=float(retrain_cfg.get("feedback_mae_ratio_vs_baseline", 1.25)),
    )

    manifest = st.bundle.manifest
    primary = manifest.get("primary_model", "random_forest")

    return {
        "model": {
            "primary": primary,
            "trained_at": manifest.get("trained_at"),
            "metrics_test": manifest.get("metrics_test"),
            "feature_importance_top": manifest.get("feature_importance", [])[:10],
        },
        "monitoring": {
            "drift": drift_status,
            "feedback_mae": advice.get("feedback_mae"),
            "retrain": {
                "retrain_recommended": advice.get("retrain_recommended"),
                "manual_approval_required": advice["manual_approval_required"],
                "reasons": advice.get("reasons"),
            },
        },
        "business": {
            "modeled_hourly_value_usd": st.ops_config.get("business", {}).get("hourly_value_usd", 85),
            "kpi_summary": KPI_SUMMARY,
            "note": "All modeled_* KPIs come from decision_engine.business_metrics.BusinessMetricsCalculator.",
        },
    }
