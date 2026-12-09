import numpy as np
import pandas as pd
import pytest

from src.classical_ml import ClassicalMLCleaner
from src.deep_learning import DeepAnomalyDetector
from src.rule_engine import RuleEngine


def test_rule_engine_safety():
    """The rule engine keeps every row and keeps invalid emails for review."""
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "email": ["a@a.com", "bad_email", "c@c.com", "d@d.com"],
            "val": [10, 20, np.nan, 40],
        }
    )

    result = RuleEngine().clean(df)

    assert result.rows_after == 4
    assert len(result.cleaned_df) == 4
    assert result.cleaned_df.loc[1, "email"] == "bad_email"


def test_classical_ml_safety():
    """Classical ML flags outliers without dropping them."""
    df = pd.DataFrame({"val": [10, 11, 10, 12, 10, 1000, 10, 11, 12, 9]})

    result = ClassicalMLCleaner().process(
        df, impute_missing=False, detect_outliers=True
    )

    assert len(result) == 10
    assert "_outlier_flag" in result.columns
    assert result["_outlier_flag"].sum() > 0
    assert result.loc[5, "_outlier_flag"]


def test_deep_learning_safety():
    """DeepAnomalyDetector returns one flag per row and never drops data."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"v1": rng.normal(0, 1, 100), "v2": rng.normal(0, 1, 100)})
    df.loc[0, "v1"] = 50
    df.loc[0, "v2"] = -50

    detector = DeepAnomalyDetector(contamination=0.05, epochs=5)
    detector.fit(df)
    if not detector.is_fitted:
        pytest.skip("PyOD/torch not available")

    flags, scores = detector.detect_anomalies(df, return_scores=True)

    assert len(flags) == len(scores) == 100
    assert flags[0]
