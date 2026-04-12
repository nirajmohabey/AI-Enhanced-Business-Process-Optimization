from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import sklearn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _artifacts_valid(settings) -> bool:
    """
    Committed manifest.json without matching .joblib files (or sklearn mismatch)
    caused CI/local tests to skip training and fail. Require full consistency.
    """
    ad = settings.artifact_dir
    mf = ad / "manifest.json"
    if not mf.exists():
        return False
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    if data.get("sklearn_version") != sklearn.__version__:
        return False
    names = data.get("models_saved")
    if not names:
        names = {
            "linear_regression",
            "random_forest",
            data.get("primary_model", "random_forest"),
        }
    for name in names:
        p = ad / f"{name}_pipeline.joblib"
        if not p.is_file():
            return False
    ref = ad / "reference_stats.json"
    if not ref.is_file():
        return False
    return True


@pytest.fixture(scope="session", autouse=True)
def ensure_artifacts():
    from core.config import get_settings
    from models.training import run_training

    settings = get_settings()
    if _artifacts_valid(settings):
        return
    csv_path = settings.data_raw_dir / settings.raw_data_filename
    run_training(csv_path, settings.artifact_dir)
