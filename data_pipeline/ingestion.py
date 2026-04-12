from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple

import pandas as pd

from data_pipeline.validation import DatasetSchema, validate_dataframe

logger = logging.getLogger(__name__)


def ingest_csv(
    path: Path | str,
    schema: DatasetSchema | None = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Load CSV, validate schema and quality rules, return dataframe + warnings.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path)
    logger.info("Loaded %s rows from %s", len(df), path)
    validated, warnings = validate_dataframe(df, schema=schema)
    logger.info("After validation: %s rows", len(validated))
    return validated, warnings


def write_processed(df: pd.DataFrame, out_dir: Path, filename: str = "validated.csv") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    df.to_csv(out_path, index=False)
    logger.info("Wrote processed dataset to %s", out_path)
    return out_path
