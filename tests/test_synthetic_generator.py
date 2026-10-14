import numpy as np
import pandas as pd

from src.trainer import SyntheticDirtyGenerator


def _build_sample_dataframe(rows: int = 40) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": pd.Series(range(1, rows + 1), dtype="int64"),
            "amount": np.random.uniform(10, 1000, size=rows),
            "created_at": pd.date_range("2024-01-01", periods=rows, freq="D"),
            "is_active": [True, False] * (rows // 2),
            "category": pd.Series(["A", "B", "C", "A"] * (rows // 4), dtype="category"),
            "name": [f"item_{i}" for i in range(rows)],
        }
    )


def test_generate_dirty_version_handles_mixed_dtypes():
    generator = SyntheticDirtyGenerator(seed=123)
    clean_df = _build_sample_dataframe()

    dirty_df, corruption_log = generator.generate_dirty_version(
        clean_df,
        missing_rate=0.08,
        duplicate_rate=0.03,
        format_corruption_rate=0.05,
        outlier_rate=0.02,
        typo_rate=0.02,
        encoding_corruption_rate=0.01,
        inconsistent_casing_rate=0.02,
        delimiter_injection_rate=0.01,
        whitespace_variant_rate=0.02,
        near_duplicate_rate=0.02,
    )

    assert isinstance(dirty_df, pd.DataFrame)
    assert isinstance(corruption_log, dict)
    # The enhanced generator may produce additional corruption log keys
    expected_base_keys = {
        "missing_injected",
        "duplicates_injected",
        "formats_corrupted",
        "outliers_injected",
        "typos_injected",
    }
    assert expected_base_keys.issubset(set(corruption_log.keys())), (
        f"Missing expected keys. Got: {set(corruption_log.keys())}"
    )
    assert len(dirty_df) >= len(clean_df)


def test_inject_missing_is_safe_for_numeric_columns():
    generator = SyntheticDirtyGenerator(seed=456)
    clean_df = pd.DataFrame(
        {
            "int_col": pd.Series([1, 2, 3, 4, 5], dtype="int64"),
            "float_col": pd.Series([1.2, 2.3, 3.4, 4.5, 5.6], dtype="float64"),
            "text_col": ["one", "two", "three", "four", "five"],
        }
    )

    dirty_df, count = generator._inject_missing(clean_df.copy(), rate=0.4)

    assert count > 0
    assert len(dirty_df) == len(clean_df)
    assert dirty_df.isna().sum().sum() > 0
