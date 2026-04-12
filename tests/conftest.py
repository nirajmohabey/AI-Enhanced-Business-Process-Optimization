from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session", autouse=True)
def ensure_artifacts():
    from core.config import get_settings
    from models.training import run_training

    settings = get_settings()
    manifest = settings.artifact_dir / "manifest.json"
    if not manifest.exists():
        csv_path = settings.data_raw_dir / settings.raw_data_filename
        run_training(csv_path, settings.artifact_dir)
