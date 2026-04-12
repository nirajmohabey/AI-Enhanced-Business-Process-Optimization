#!/usr/bin/env python3
"""Train all registered models and write artifacts under models/artifacts/."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import get_settings
from models.training import run_training

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("bpo.train")


def main() -> int:
    settings = get_settings()
    csv_path = settings.data_raw_dir / settings.raw_data_filename
    if not csv_path.exists():
        logger.error("Missing dataset: %s", csv_path)
        return 1
    manifest = run_training(csv_path, settings.artifact_dir)
    logger.info("Primary model: %s", manifest.get("primary_model"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
