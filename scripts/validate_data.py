#!/usr/bin/env python3
"""CLI: ingest + validate raw CSV (prints warnings, exits non-zero on failure)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import get_settings
from data_pipeline.ingestion import ingest_csv


def main() -> int:
    settings = get_settings()
    path = settings.data_raw_dir / settings.raw_data_filename
    try:
        _, warnings = ingest_csv(path)
        for w in warnings:
            print("WARN:", w)
        print("OK:", path)
        return 0
    except Exception as e:
        print("ERROR:", e)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
