from __future__ import annotations

import pandas as pd
import pytest

from data_pipeline.validation import validate_dataframe


def test_validate_drops_nulls():
    df = pd.DataFrame(
        {
            "Task_Name": ["A", None, "B"],
            "Duration_Hours": [1.0, 2.0, 3.0],
            "Error_Rate": [1.0, 2.0, 3.0],
            "Cost_USD": [10.0, 20.0, 30.0],
        }
    )
    out, warnings = validate_dataframe(df)
    assert len(out) == 2
    assert any("nulls" in w.lower() for w in warnings)


def test_validate_requires_columns():
    df = pd.DataFrame({"x": [1]})
    with pytest.raises(ValueError):
        validate_dataframe(df)
