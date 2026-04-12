from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import pandas as pd


@dataclass(frozen=True)
class DatasetSchema:
    required_columns: Tuple[str, ...] = (
        "Task_Name",
        "Duration_Hours",
        "Error_Rate",
        "Cost_USD",
    )
    numeric_columns: Tuple[str, ...] = ("Duration_Hours", "Error_Rate", "Cost_USD")
    categorical_columns: Tuple[str, ...] = ("Task_Name",)


def validate_dataframe(df: pd.DataFrame, schema: DatasetSchema | None = None) -> Tuple[pd.DataFrame, List[str]]:
    """
    Validate schema, required fields, and basic ranges.
    Returns (validated_df, list of warning messages).
    """
    schema = schema or DatasetSchema()
    warnings: List[str] = []

    missing = [c for c in schema.required_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    for col in schema.numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df = df.dropna(subset=list(schema.required_columns))
    if len(df) < before:
        warnings.append(f"Dropped {before - len(df)} rows with nulls in required columns.")

    if (df["Duration_Hours"] <= 0).any():
        bad = int((df["Duration_Hours"] <= 0).sum())
        df = df[df["Duration_Hours"] > 0]
        warnings.append(f"Removed {bad} rows with non-positive Duration_Hours.")

    if (df["Cost_USD"] < 0).any():
        bad = int((df["Cost_USD"] < 0).sum())
        df = df[df["Cost_USD"] >= 0]
        warnings.append(f"Removed {bad} rows with negative Cost_USD.")

    df["Error_Rate"] = df["Error_Rate"].clip(lower=0, upper=100)
    df["Task_Name"] = df["Task_Name"].astype(str).str.strip()
    df = df[df["Task_Name"].str.len() > 0]

    return df, warnings
