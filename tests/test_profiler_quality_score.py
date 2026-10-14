"""
tests/test_profiler_quality_score.py
Verifies the DataProfiler quality score formula, breakdown components,
and the new whitespace_count / invalid_examples / outlier_count fields.
"""

import pandas as pd
import numpy as np
from src.profiler import DataProfiler


def make_profiler() -> DataProfiler:
    return DataProfiler()


# ---------------------------------------------------------------------------
# Score range
# ---------------------------------------------------------------------------
def test_quality_score_in_range():
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    profile = make_profiler().profile(df, "test.csv")
    assert 0 <= profile.overall_quality_score <= 100


def test_clean_dataset_scores_high():
    df = pd.DataFrame(
        {
            "id": range(100),
            "name": [f"Name_{i}" for i in range(100)],
            "value": np.random.uniform(0, 100, 100),
        }
    )
    profile = make_profiler().profile(df)
    assert profile.overall_quality_score >= 70


def test_dirty_dataset_scores_lower():
    """A dataset with many nulls should score below a clean one."""
    clean = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": ["x", "y", "z", "w", "v"]})
    dirty = pd.DataFrame(
        {"a": [1, np.nan, np.nan, np.nan, 5], "b": [np.nan, np.nan, "z", np.nan, "v"]}
    )
    p_clean = make_profiler().profile(clean)
    p_dirty = make_profiler().profile(dirty)
    assert p_clean.overall_quality_score > p_dirty.overall_quality_score


# ---------------------------------------------------------------------------
# Breakdown components
# ---------------------------------------------------------------------------
def test_quality_breakdown_has_all_keys():
    df = pd.DataFrame({"x": [1, 2, 3]})
    profile = make_profiler().profile(df)
    expected_keys = {
        "missing_values",
        "duplicates",
        "type_consistency",
        "format_consistency",
        "outliers",
        "schema_validity",
        "pii_risk",
        "column_health",
    }
    assert expected_keys.issubset(set(profile.quality_score_breakdown.keys()))


def test_breakdown_values_are_non_negative():
    df = pd.DataFrame({"a": [1, np.nan, 3], "b": ["x", "x", "x"]})
    profile = make_profiler().profile(df)
    for key, val in profile.quality_score_breakdown.items():
        assert val >= 0, f"Negative score component: {key}={val}"


# ---------------------------------------------------------------------------
# ColumnProfile — whitespace_count
# ---------------------------------------------------------------------------
def test_whitespace_count_detected():
    df = pd.DataFrame({"name": ["  Alice", "Bob", "  Carol  ", "Dave"]})
    profile = make_profiler().profile(df)
    col = profile.column_profiles[0]
    assert col.whitespace_count >= 2


def test_whitespace_count_zero_on_clean():
    df = pd.DataFrame({"name": ["Alice", "Bob", "Carol"]})
    profile = make_profiler().profile(df)
    col = profile.column_profiles[0]
    assert col.whitespace_count == 0


# ---------------------------------------------------------------------------
# ColumnProfile — invalid_examples
# ---------------------------------------------------------------------------
def test_invalid_examples_detected():
    df = pd.DataFrame({"val": ["hello", "N/A", "-", "NULL", "world"]})
    profile = make_profiler().profile(df)
    col = profile.column_profiles[0]
    assert len(col.invalid_examples) >= 2


def test_invalid_examples_empty_on_clean():
    df = pd.DataFrame({"val": ["hello", "world", "foo"]})
    profile = make_profiler().profile(df)
    col = profile.column_profiles[0]
    assert len(col.invalid_examples) == 0


# ---------------------------------------------------------------------------
# ColumnProfile — outlier_count
# ---------------------------------------------------------------------------
def test_outlier_count_detected():
    # 1000 is clearly an outlier in [1,2,3,4,5]
    df = pd.DataFrame({"num": [1.0, 2.0, 3.0, 4.0, 5.0, 1000.0]})
    profile = make_profiler().profile(df)
    col = profile.column_profiles[0]
    assert col.outlier_count >= 1


def test_outlier_count_zero_on_uniform():
    df = pd.DataFrame({"num": [10.0, 11.0, 10.5, 10.8, 11.2]})
    profile = make_profiler().profile(df)
    col = profile.column_profiles[0]
    assert col.outlier_count == 0


# ---------------------------------------------------------------------------
# Per-column quality scores
# ---------------------------------------------------------------------------
def test_column_quality_score_in_range():
    df = pd.DataFrame({"a": [1, np.nan, np.nan, 4, 5]})
    profile = make_profiler().profile(df)
    for col in profile.column_profiles:
        assert 0 <= col.quality_score <= 100
