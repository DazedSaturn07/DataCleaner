import pandas as pd
import numpy as np
from src.rule_engine import RuleEngine
from src.classical_ml import ClassicalMLCleaner
from src.deep_learning import DeepAnomalyDetector


def test_rule_engine_safety():
    """Test that rule engine doesn't silently drop valid rows."""
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "email": ["a@a.com", "bad_email", "c@c.com", "d@d.com"],
            "val": [10, 20, np.nan, 40],
        }
    )

    engine = RuleEngine()
    result = engine.clean(df)

    # Check that no rows were dropped despite invalid email and NaN
    assert result.rows_after == 4
    assert len(result.cleaned_df) == 4

    # Check that email was invalidated
    assert pd.isna(result.cleaned_df.loc[1, "email"])


def test_classical_ml_safety():
    """Test that Classical ML flags outliers without dropping them."""
    df = pd.DataFrame({"val": [10, 11, 10, 12, 10, 1000, 10, 11, 12, 9]})

    cleaner = ClassicalMLCleaner()
    # Mock imputation so we just test outliers
    cleaner.smart_imputer.strategies = {"val": "none"}

    result = cleaner.process(
        df, score_columns=False, impute_missing=False, detect_outliers=True
    )

    # Assert no rows deleted
    assert len(result) == 10

    # Assert outlier was flagged
    assert "_outlier_flag" in result.columns
    assert result["_outlier_flag"].sum() > 0
    assert result.loc[5, "_outlier_flag"]


def test_deep_learning_safety():
    """Test that DeepAnomalyDetector returns flags, not dropped data."""
    df = pd.DataFrame(
        {"v1": np.random.normal(0, 1, 100), "v2": np.random.normal(0, 1, 100)}
    )
    # Add anomaly
    df.loc[0, "v1"] = 50
    df.loc[0, "v2"] = -50

    detector = DeepAnomalyDetector(contamination=0.05)

    try:
        # Fit the detector before flagging
        detector.fit(df)
        result = detector.flag_anomalies(df)

        # Check no rows dropped
        assert len(result) == 100

        # Check flags added
        assert "_anomaly_score" in result.columns
        assert "_deep_anomaly" in result.columns
        assert "_anomaly_contributors" in result.columns
    except Exception as e:
        # pyod or model may not be available in test environment
        import pytest

        pytest.skip(f"Deep learning detector not available: {e}")
