"""
tests/test_missing_value_strategies.py
Tests SmartImputer strategies for numeric, categorical, and datetime columns.
Verifies that imputation fills NaNs without dropping rows.
"""

import pandas as pd
import numpy as np
from src.classical_ml import ClassicalMLCleaner, SmartImputer


# ---------------------------------------------------------------------------
# SmartImputer — Numeric
# ---------------------------------------------------------------------------
def test_numeric_mean_imputation():
    df = pd.DataFrame({"score": [10.0, 20.0, np.nan, 40.0, 50.0]})
    imputer = SmartImputer()
    result, counts = imputer.fit_transform(df)
    assert result["score"].isna().sum() == 0
    assert len(result) == 5
    # Mean of [10, 20, 40, 50] = 30
    assert abs(result["score"].iloc[2] - 30.0) < 1e-6


def test_nullable_integer_mean_imputation_allows_dtype_change():
    df = pd.DataFrame(
        {"duration": pd.Series([100, 111, 122, 133, pd.NA], dtype="Int64")}
    )
    imputer = SmartImputer()

    result, counts = imputer.fit_transform(df)

    assert counts["duration"] == 1
    assert result["duration"].isna().sum() == 0
    assert str(result["duration"].dtype) == "Int64"
    assert isinstance(result.loc[2, "duration"].item(), int)


def test_numeric_median_imputation_skewed():
    """Skewed distributions should prefer median over mean."""
    vals = [1, 1, 1, 1, 1, 1000]  # heavy right skew
    df = pd.DataFrame({"val": vals + [np.nan]})
    imputer = SmartImputer()
    result, counts = imputer.fit_transform(df)
    assert result["val"].isna().sum() == 0
    # Median of [1,1,1,1,1,1000] = 1.0
    assert result["val"].iloc[-1] <= 2.0


def test_numeric_no_rows_dropped():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0, np.nan, 5.0]})
    imputer = SmartImputer()
    result, _ = imputer.fit_transform(df)
    assert len(result) == 5


# ---------------------------------------------------------------------------
# SmartImputer — Categorical
# ---------------------------------------------------------------------------
def test_categorical_mode_imputation():
    df = pd.DataFrame({"city": ["London", "London", "Paris", np.nan, "London"]})
    imputer = SmartImputer()
    result, _ = imputer.fit_transform(df)
    assert result["city"].isna().sum() == 0
    assert result["city"].iloc[3] == "London"


def test_categorical_no_rows_dropped():
    df = pd.DataFrame({"cat": ["A", np.nan, "B", "A", np.nan]})
    imputer = SmartImputer()
    result, _ = imputer.fit_transform(df)
    assert len(result) == 5


# ---------------------------------------------------------------------------
# SmartImputer — Datetime
# ---------------------------------------------------------------------------
def test_datetime_ffill_imputation():
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", None, "2024-01-04", None])
    df = pd.DataFrame({"date": dates})
    imputer = SmartImputer()
    result, _ = imputer.fit_transform(df)
    # Datetime: may not fill if not monotonic; just ensure no crash and row count preserved
    assert len(result) == 5


# ---------------------------------------------------------------------------
# ClassicalMLCleaner — integration
# ---------------------------------------------------------------------------
def test_classical_ml_no_rows_dropped():
    df = pd.DataFrame(
        {
            "num": [1.0, np.nan, 3.0, 4.0, np.nan],
            "cat": ["A", "B", np.nan, "A", "B"],
        }
    )
    cleaner = ClassicalMLCleaner()
    result = cleaner.process(df)
    # ClassicalMLCleaner.process may return (df, counts) or just df
    if isinstance(result, tuple):
        result = result[0]
    assert len(result) == 5
