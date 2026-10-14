import joblib
import pandas as pd

from src import trainer as trainer_module
from src.utils import detect_encoding, load_dataset, setup_logging


def test_load_dataset_handles_late_utf8_after_ascii_sample(tmp_path):
    csv_path = tmp_path / "late_utf8.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        f.write("name\n")
        for i in range(20000):
            f.write(f"row_{i:05d}\n")
        f.write("cafe\n")
        f.write("café\n")

    assert detect_encoding(csv_path).lower() == "utf-8"

    df = load_dataset(csv_path, silent=True)

    assert df.iloc[-1, 0] == "café"


def test_load_dataset_reads_xlsx_headers_without_rows(tmp_path):
    xlsx_path = tmp_path / "headers.xlsx"
    pd.DataFrame(
        {
            "amount": [1, 2],
            "city": ["Delhi", "Mumbai"],
        }
    ).to_excel(xlsx_path, index=False)

    df = load_dataset(xlsx_path, max_rows=0, silent=True)

    assert df.empty
    assert list(df.columns) == ["amount", "city"]


def test_load_dataset_preserves_inline_xlsx_headers(tmp_path):
    from openpyxl import Workbook

    xlsx_path = tmp_path / "inline_headers.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["Brand", "brand", "price"])
    sheet.append(["Acme", "acme", 10])
    workbook.save(xlsx_path)

    df = load_dataset(xlsx_path, max_rows=0, silent=True)

    assert list(df.columns) == ["Brand", "brand", "price"]


def test_training_saves_fitted_classical_imputer_state(tmp_path, monkeypatch):
    class DummyDeepAnomalyDetector:
        def __init__(self, *args, device=None, **kwargs):
            self.device = device or "cpu"
            self.is_fitted = False

        def fit(self, df):
            self.is_fitted = True

        def save_model(self, filename):
            return None

    setup_logging(log_to_file=False)
    monkeypatch.setattr(trainer_module, "DeepAnomalyDetector", DummyDeepAnomalyDetector)

    training_dir = tmp_path / "training"
    models_dir = tmp_path / "models"
    training_dir.mkdir()

    train_df = pd.DataFrame(
        {
            "amount": [1.0, None, 3.0, 4.0],
            "city": ["Delhi", None, "Delhi", "Mumbai"],
        }
    )
    train_df.to_csv(training_dir / "sample.csv", index=False)

    model_trainer = trainer_module.ModelTrainer(
        training_data_dir=training_dir,
        models_dir=models_dir,
    )
    results = model_trainer.train_all(
        generate_synthetic=False,
        max_rows_per_file=10,
        max_rows_per_schema=10,
        max_files=1,
    )

    from src.rule_engine import RuleEngine
    from src.parsing import schema_fingerprint

    schema_hash = schema_fingerprint(
        RuleEngine()
        .clean(load_dataset(training_dir / "sample.csv", silent=True))
        .cleaned_df
    )
    state_path = models_dir / "classical" / f"classical_state_{schema_hash}.pkl"
    state = joblib.load(state_path)

    assert results["datasets_processed"] == 1
    assert state["strategies"]["amount"] in {"mean", "median"}
    assert state["strategies"]["city"] == "mode"
