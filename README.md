# AI-Enhanced Business Process Optimization

Train a model on operating costs, then compare how changes to a process affect its predicted cost. The optimizer searches within the constraints you set.

---

## 1. Problem statement

Business teams need to **estimate process cost** from task context (duration, quality/error signals, task type), **compare what-if operating points**, and **prioritize improvements**—without ad-hoc spreadsheets or opaque black-box text. The system must be **auditable** (explicit KPI math), **deployable**, and **observable** (prediction logging, drift vs training, feedback loop).

---

## 2. Solution overview

This repository implements a **layered AI system**:

1. **Data** — CSV ingestion with schema and quality rules.  
2. **Features** — Consistent online/offline feature rows (lightweight feature-store pattern).  
3. **ML** — `sklearn` **pipelines** (preprocess + regressor): linear baseline, Random Forest, XGBoost; primary model selected by **validation MAE**, refitted on train plus validation, then reported once on test rows; **permutation importance** of the raw inputs persisted.  
4. **Decision engine** — Same **KPI calculator** for `/predict`, `/simulate`, and `/optimize`; rule-based **structured recommendations** (no free-form LLM in the critical path).  
5. **API** — **FastAPI** with OpenAPI docs, CORS, health check.  
6. **Monitoring** — SQLite stores trusted predictions and optional actual costs. Drift and retraining advice use bounded windows of trusted sources.
7. **Deployment** — Dockerfile (train at build), Compose, GitHub Actions CI.

---

## 3. System architecture

### Layer flow (strict separation)

| Layer | Package / path | Responsibility |
|--------|----------------|----------------|
| **Data** | `data_pipeline/` | Ingest CSV, validate columns, ranges, nulls |
| **Features** | `features/` | `FeatureComputer`, `FeatureStore` (training + online rows) |
| **ML** | `models/` | Train, evaluate, save `joblib` + `manifest.json` + `reference_stats.json` |
| **Decision** | `decision_engine/` | `BusinessMetricsCalculator`, `ScenarioSimulator`, `ProcessOptimizer`, `StructuredRecommendationEngine` |
| **API** | `api/` | FastAPI routes, dependencies, static UI |
| **Monitoring** | `monitoring/` | `FeedbackStore`, `DriftDetector`, `RetrainAdvisor` |
| **Config** | `core/config.py`, `configs/default.yaml`, `.env` | Paths, thresholds, business assumptions |
| **Ops** | `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` | Container + CI |

### Architecture diagram (text)

```
┌─────────────────────────────────────────────────────────────────┐
│  Raw data (CSV)                                                  │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  Data layer: ingestion + validation (data_pipeline)              │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  Feature layer: FeatureStore / FeatureComputer (features)        │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  ML layer: preprocess → Linear / RF / XGB → metrics + importance │
│  Artifacts: models/artifacts/*.joblib, manifest, reference_stats   │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  Decision engine: simulate · optimize · structured recommendations │
│  KPIs: BusinessMetricsCalculator (single source of truth)        │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  API layer: FastAPI — /predict /simulate /optimize /feedback     │
│             /metrics /health  +  optional web UI                 │
└────────────┬───────────────────────────────┬─────────────────────┘
             │                               │
             ▼                               ▼
┌────────────────────────┐     ┌──────────────────────────────────┐
│  Client / dashboard    │     │  Monitoring: SQLite predictions    │
│  (browser / HTTP)    │     │  feedback MAE · drift · retrain    │
└────────────────────────┘     └──────────────────────────────────┘
```

**Rule:** API and decision code do not reimplement preprocessing; they use trained **pipelines** and shared **KPI** functions.

---

## 4. Core capabilities

| Capability | Where |
|------------|--------|
| Schema validation & cleaning | `data_pipeline/validation.py`, `ingestion.py` |
| Training + model comparison | `models/training.py`, `evaluation.py` |
| Inference bundle load | `models/inference.py` |
| What-if scenarios + KPIs | `POST /simulate` → `decision_engine/simulator.py` |
| Grid optimization | `POST /optimize` → `decision_engine/optimizer.py` |
| Structured recommendations | `POST /predict` → `decision_engine/recommendations.py` |
| Prediction audit trail | `monitoring/feedback_store.py` |
| Drift vs training | `monitoring/drift.py` |
| Retrain signals | `monitoring/retrain.py` + `GET /metrics` |

---

## 5. Tech stack

- **Language:** Python 3.11+ (CI); 3.10+ generally OK  
- **API:** FastAPI, Uvicorn, Pydantic v2, pydantic-settings  
- **ML:** scikit-learn (pipelines, ColumnTransformer, OneHotEncoder), XGBoost, joblib, numpy, pandas  
- **Config:** YAML + environment variables (`BPO_*`)  
- **Ops:** Docker, Docker Compose, GitHub Actions  
- **Tests:** pytest, httpx (via Starlette TestClient)

---

## 6. Setup instructions

### Local

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python scripts/train_all.py
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

- **UI:** http://127.0.0.1:8000/  
- **OpenAPI:** http://127.0.0.1:8000/docs  
- **Health:** http://127.0.0.1:8000/health  

### Docker

```bash
docker compose up --build
```

Training runs during the image build. Compose binds port 8000 to loopback.
Use local quota-controlled volumes for `monitoring/data` and `logs`. Allow
space for the 16 MiB SQLite database and its rollback journal. API logs rotate
at 1 MiB with three backups. Compose limits container logs separately.

### Configuration

- **`configs/default.yaml`** — drift/retrain thresholds, modeled hourly rate for labor-value KPIs.  
- **`.env.example`** — copy to `.env` for `BPO_LOG_LEVEL`, `BPO_CONFIG_YAML_PATH`, `BPO_CORS_ORIGINS`, etc.  
- **File logging:** `logs/api.log` (logger namespace `bpo` / `bpo.api`).

### Data

- Default CSV: `data/business_process_data.csv`  
- Regenerate synthetic demo data: `python data/generate_dataset.py`  
- Validate raw file: `python scripts/validate_data.py`

### Tests

```bash
python -m pytest -q
```

`pytest` will **train models automatically** on first run if `models/artifacts/` is missing valid `*.joblib` files or the scikit-learn version no longer matches the training metadata (artifacts are **not** committed—only `models/artifacts/.gitkeep` is in git).

---

## 7. Example API usage

### Trusted clients and previews

The browser and unauthenticated callers can preview predictions and simulations.
Previews return a null prediction ID and never enter the monitoring data.
Set `BPO_TRUSTED_CLIENTS` on the server to a JSON object mapping approved
source names to distinct random bearer tokens. Generate a separate value for
each source with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
Provision each caller with just its own token as `BPO_TOKEN`. Use TLS for
remote access. An unconfigured server rejects optimization and feedback.

The same client that registered a prediction can attach its actual cost once,
from $0 through $1,000,000. Monitoring uses the median of source-level means
from at least three distinct clients. Drift considers the last 200 trusted
predictions in this worker. Feedback MAE considers the latest 1,000 actuals.
An operator must review the advice and separately authorize training.

SQLite stores up to 10,000 predictions for 30 days. Writes and readiness
checks prune expired rows. Monitor `/ready` for storage pressure and `/health`
for liveness. When upgrading, archive legacy JSONL separately. The API
starts a new trusted database and leaves old, unattributed records untouched.

Each worker admits eight concurrent requests to the guarded routes, including
one optimization, with a 16 KiB request limit and a five-second body deadline.
The per-minute limits are 300 total, 60 per network address, 30 per principal
and five optimizations per principal. Apply shared limits at the proxy when
running multiple workers. Searches have a ten-second response deadline.
A timed-out native model call retains its slot until it finishes.

**Register a trusted prediction for feedback**

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Authorization: Bearer $BPO_TOKEN" \
  -H "Content-Type: application/json" \
  -d "{\"task_name\":\"Coding\",\"duration_hours\":8,\"error_rate\":4}"
```

**Simulate scenarios**

```bash
curl -s -X POST http://127.0.0.1:8000/simulate \
  -H "Content-Type: application/json" \
  -d "{\"task_name\":\"Coding\",\"baseline_duration_hours\":10,\"baseline_error_rate\":5,\"scenarios\":[{\"duration_hours\":8,\"error_rate\":3}]}"
```

**Optimize (minimize predicted cost over a bounded grid)**

```bash
curl -s -X POST http://127.0.0.1:8000/optimize \
  -H "Authorization: Bearer $BPO_TOKEN" \
  -H "Content-Type: application/json" \
  -d "{\"mode\":\"minimize_cost\",\"task_name\":\"Coding\",\"current_duration_hours\":10,\"current_error_rate\":5,\"max_reduction_pct\":25}"
```

**Attach actual cost (closes the loop)**

```bash
curl -s -X POST http://127.0.0.1:8000/feedback \
  -H "Authorization: Bearer $BPO_TOKEN" \
  -H "Content-Type: application/json" \
  -d "{\"prediction_id\":\"<uuid-from-predict>\",\"actual_cost_usd\":1200}"
```

**Monitoring & model quality**

```bash
curl -s http://127.0.0.1:8000/metrics
```

---

## 8. Business impact (modeled)

All `modeled_*` fields are **explicit projections** for decision support (see `decision_engine/business_metrics.py` and `KPI_SUMMARY` in code). They are **consistent** across:

- **`/predict`** — `modeled_business_impact`: compares **primary vs linear** model at the **same** operating point (duration/error unchanged → throughput/efficiency deltas are zero; cost delta reflects model disagreement).  
- **`/predict` recommendations** — `estimated_impact_usd` is the model's own cost difference at the training average. It is `null` when the model found no effect. In the bundled synthetic data cost is hours times a random rate, so error rate and task have no effect on cost.  
- **`/simulate`** — per-scenario **cost reduction %, efficiency gain %, throughput (cycle-time proxy), labor value, error reduction** vs the stated baseline scenario. A percentage is `null` when its baseline is zero; `modeled_error_change_points` still shows the change.  
- **`/optimize`** — both modes start from your **current** state, which must lie inside the training data. **minimize_cost** searches states that are shorter and cleaner by at most `max_reduction_pct` (25 by default) and keeps the current state when nothing is cheaper; **target_cost** compares **current** vs **recommended** state and reports `target_met`. When it is `false`, no searched point is within the tolerance and the closest point is returned with `searched_cost_range`.

**Bundled-data result (seed 42, 2,000 test rows, MAE in USD):** linear 231.0, Random Forest 241.3, XGBoost 247.3. The linear baseline has the lowest error, so the tree models do not add accuracy on this dataset. The primary is still the better of the two tree models, because the linear model is kept as the comparison baseline.

**Disclaimer:** Not audited financials or guaranteed operational savings—intended for portfolio-grade **system design** and **product narrative** with honest labeling.

---

## Repository map (quick)

```
data_pipeline/   features/   models/   decision_engine/
monitoring/      api/        core/     configs/
scripts/         tests/      data/
```

---

## License

MIT — see [`LICENSE`](LICENSE).
