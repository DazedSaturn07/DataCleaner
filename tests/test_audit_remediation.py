"""
Regression tests for the audit remediation work:
- Resilient ingestion (ragged rows, broken quotes, NUL/control bytes, mojibake)
- Packed-column schema recovery with header promotion
- Evidence-based report provenance (real diagnostics, not hallucinated)
- True reuse of trained classical ML strategies
- Structured batch failure records
"""

import json
import logging

import pandas as pd

from src.cleaner import HybridCleaner
from src.profiler import DataProfiler
from src.rule_engine import RuleEngine
from src.utils import (
    load_dataset_with_diagnostics,
    LoadDiagnostics,
    setup_logging,
)

setup_logging(log_level=logging.ERROR, log_to_file=False)


# ---------------------------------------------------------------------------
# Phase 1: resilient ingestion
# ---------------------------------------------------------------------------
def test_ingestion_recovers_ragged_rows_without_raising(tmp_path):
    csv_path = tmp_path / "ragged.csv"
    csv_path.write_text("a,b,c\n1,2,3\n4,5,6,7,8\n9,10\n13,14,15\n", encoding="utf-8")
    df, diag = load_dataset_with_diagnostics(csv_path, silent=True)

    assert isinstance(diag, LoadDiagnostics)
    assert diag.failure_class is None
    assert df.shape[1] == 5
    # Extra fields and records are retained for review rather than skipped.
    assert diag.recovery_used is True
    assert diag.skipped_rows == 0
    assert len(df) == 4
    assert diag.parser_engine in {"python", "manual"}


def test_ingestion_strips_nul_and_control_bytes(tmp_path):
    csv_path = tmp_path / "nul.csv"
    with open(csv_path, "wb") as f:
        f.write(b"a,b\n1,2\n3,\x00\x004\n5,6\n")

    df, diag = load_dataset_with_diagnostics(csv_path, silent=True)

    assert diag.had_nul_bytes is True
    assert diag.control_bytes_stripped >= 2
    assert diag.failure_class is None
    assert len(df) == 3


def test_ingestion_clean_file_reports_high_confidence(tmp_path):
    csv_path = tmp_path / "clean.csv"
    csv_path.write_text("x,y,z\n1,2,3\n4,5,6\n", encoding="utf-8")

    df, diag = load_dataset_with_diagnostics(csv_path, silent=True)

    assert diag.parser_engine == "c"
    assert diag.recovery_used is False
    assert diag.delimiter_used == ","
    assert diag.delimiter_confidence == 1.0
    assert diag.parsed_rows == 2


def test_ingestion_recovers_mojibake_without_crashing(tmp_path):
    # cp1252 bytes that are not valid utf-8 should fall back gracefully
    csv_path = tmp_path / "mojibake.csv"
    with open(csv_path, "wb") as f:
        f.write(b"name,city\nJose,M\xe9xico\nAnna,Z\xfcrich\n")

    df, diag = load_dataset_with_diagnostics(csv_path, silent=True)

    assert diag.failure_class is None
    assert len(df) == 2
    assert diag.encoding_used is not None


# ---------------------------------------------------------------------------
# Phase 2: packed-column schema recovery
# ---------------------------------------------------------------------------
def _clean_with_rules(df):
    profile = DataProfiler().profile(df, "t")
    return RuleEngine(
        {"split_packed_columns": True, "promote_packed_header": True}
    ).clean(df, profile=profile)


def test_packed_header_promoted_from_column_label():
    df = pd.DataFrame(
        {
            "name,id,class,age,number,salary": [
                "John,1,A,20,555,5000",
                "Jane,2,B,21,556,6000",
                "Bob,3,A,22,557,7000",
            ]
        }
    )
    result = _clean_with_rules(df)
    cols = list(result.cleaned_df.columns)

    assert cols == ["name", "id", "class", "age", "number", "salary"]
    assert len(result.cleaned_df) == 3  # no data row dropped
    assert any(a.operation_id == "text_to_columns" for a in result.actions)


def test_packed_header_promoted_from_first_data_row():
    df = pd.DataFrame(
        {
            "data": [
                "name,id,class,age",
                "John,1,A,20",
                "Jane,2,B,21",
            ]
        }
    )
    result = _clean_with_rules(df)
    cols = list(result.cleaned_df.columns)

    assert cols == ["name", "id", "class", "age"]
    assert len(result.cleaned_df) == 2  # header row removed
    recovery = [a for a in result.actions if a.operation_id == "text_to_columns"]
    assert recovery and "first data row" in recovery[0].description


def test_packed_numeric_only_falls_back_to_generic_names():
    # First row is numeric -> not header-like -> generic names, no row dropped
    df = pd.DataFrame(
        {
            "vals": ["1,2,3", "4,5,6", "7,8,9"],
        }
    )
    result = _clean_with_rules(df)
    cols = list(result.cleaned_df.columns)

    assert all(c.startswith("vals_") for c in cols)
    assert len(result.cleaned_df) == 3


# ---------------------------------------------------------------------------
# Phase 3: report provenance (real values, not hallucinated)
# ---------------------------------------------------------------------------
def test_json_report_contains_real_ingestion_and_safety(tmp_path):
    csv_path = tmp_path / "packed.csv"
    csv_path.write_text('"name,id,age"\n"John,1,20"\n"Jane,2,21"\n', encoding="utf-8")
    out = tmp_path / "out"
    cleaner = HybridCleaner(
        output_dir=out,
        config={
            "apply_dl": False,
            "generate_report": True,
            "report_formats": ["json"],
            "export": {"export_mode": "single"},
        },
    )
    result = cleaner.clean_file(str(csv_path), output_name="packed_clean")
    assert result.success

    report = json.loads((out / "packed_clean_report.json").read_text(encoding="utf-8"))
    ingestion = report["ingestion"]
    assert ingestion is not None
    assert ingestion["parser_engine"] in {"c", "python", "manual"}
    assert ingestion["parsed_rows"] == 2
    assert ingestion["status"] in {"clean", "recovered"}

    safety = report["pipeline_safety"]
    assert safety is not None
    assert "checks_run" in safety
    assert "row_preservation" in safety["checks_run"]

    # Result object carries provenance too
    assert result.load_diagnostics is not None
    assert result.safety_passed is not None


def test_failed_load_yields_structured_failure_class(tmp_path):
    bad = tmp_path / "bad.unsupportedext"
    bad.write_text("nothing", encoding="utf-8")
    cleaner = HybridCleaner(
        output_dir=tmp_path / "out",
        config={"apply_dl": False, "generate_report": False},
    )
    result = cleaner.clean_file(str(bad))
    assert result.success is False
    assert result.failure_class is not None


# ---------------------------------------------------------------------------
# Phase 5: true reuse of trained classical strategies
# ---------------------------------------------------------------------------
def test_smart_imputer_fit_missing_preserves_loaded_strategy():
    from src.classical_ml import SmartImputer

    imputer = SmartImputer()
    # Simulate a loaded/trained strategy that should NOT be overwritten
    imputer.strategies = {"a": "median"}

    df = pd.DataFrame({"a": [1.0, None, 3.0], "b": ["x", None, "x"]})
    imputer.fit_missing(df)

    # Loaded strategy retained, new column gets an adaptive strategy
    assert imputer.strategies["a"] == "median"
    assert "b" in imputer.strategies


def test_classical_cleaner_reuses_loaded_strategies(tmp_path, monkeypatch):
    from src.classical_ml import ClassicalMLCleaner

    cleaner = ClassicalMLCleaner(model_dir=tmp_path)
    # Force a "trained" strategy that differs from what fit() would pick,
    # then confirm process() reuses it instead of refitting.
    cleaner.smart_imputer.strategies = {"a": "mode"}
    cleaner.models_loaded = True

    df = pd.DataFrame({"a": [1.0, None, 3.0, None, 5.0]})
    cleaner.process(df, score_columns=False, impute_missing=True, detect_outliers=False)

    # Strategy stayed 'mode' (reused) rather than being recomputed to mean/median
    assert cleaner.smart_imputer.strategies["a"] == "mode"


# ---------------------------------------------------------------------------
# Phase 6: structured batch failure records
# ---------------------------------------------------------------------------
def test_batch_diagnostics_serializer_and_failure_record(tmp_path):
    import batch_cleaner
    from datetime import datetime

    diag = LoadDiagnostics(
        encoding_used="utf-8",
        delimiter_used=",",
        parser_engine="python",
        recovery_used=True,
        recovered_rows=4,
        skipped_rows=1,
    )
    d = batch_cleaner._diagnostics_to_dict(diag)
    assert d["parser_status"] == "recovered"
    assert d["skipped_rows"] == 1

    rec = batch_cleaner._worker_failure_result(
        tmp_path / "x.csv", "boom", datetime.now(), failure_class="parse", diagnostics=d
    )
    assert rec["success"] is False
    assert rec["failure_class"] == "parse"
    # Traceback is demoted under debug, not the primary signal
    assert "debug" in rec and "traceback" in rec["debug"]
    assert "traceback" not in rec
