import numpy as np
import pandas as pd
from pathlib import Path

from src import cleaner as cleaner_module


class DummyDeepAnomalyDetector:
    def __init__(self, *args, **kwargs):
        self.fit_called = False
        self.is_fitted = True

    def load_model(self, filename):
        return True

    def fit(self, df):
        self.fit_called = True

    def detect_anomalies(self, df, return_scores=False):
        anomalies = np.zeros(len(df), dtype=bool)
        anomalies[1] = True
        scores = np.linspace(0.0, 1.0, len(df))
        if return_scores:
            return anomalies, scores
        return anomalies


def test_hybrid_cleaner_records_deep_learning_anomaly_actions(monkeypatch):
    cleaner = cleaner_module.HybridCleaner(
        output_dir=Path("Archive/verification/optional-model-output"),
        config={
            "apply_rules": False,
            "apply_ml": False,
            "apply_validation": False,
            "apply_dl": True,
            "generate_report": False,
            "export": {"export_mode": "single"},
        },
    )
    cleaner._dl_detector = DummyDeepAnomalyDetector()
    df = pd.DataFrame(
        {
            "amount": [10, 999, 12, 11],
            "category": ["a", "z", "a", "b"],
        }
    )

    cleaned_df, _, _ = cleaner.clean_dataframe(df, filename="pipeline.csv")

    assert len(cleaned_df) == len(df)
    assert cleaner.deep_anomalies_flagged == 1
    assert any(a.action_type == "anomaly_detection" for a in cleaner.all_actions)
    anomaly_action = next(
        a for a in cleaner.all_actions if a.action_type == "anomaly_detection"
    )
    assert anomaly_action.rows_affected == 1
