"""Data-integrity regressions. These tests never fit or run a model."""

import json
import sys

import pandas as pd
import pytest
from openpyxl import load_workbook

from src.cleaner import HybridCleaner
from src.export_manager import ExportManager
from src.parsing import parse_date, parse_number, unique_headers
from src.rule_engine import RuleEngine
from src.utils import DatasetLoadError, load_dataset_with_diagnostics, save_dataset
from src.validator import DatasetValidator


def test_identifiers_and_literal_na_survive_ingestion(tmp_path):
    source = tmp_path / "identifiers.csv"
    source.write_text(
        "customer_id,country,year\n000012,NA,2024\n000013,US,2025\n", encoding="utf-8"
    )
    data, _ = load_dataset_with_diagnostics(source)
    cleaned = RuleEngine().clean(data).cleaned_df
    assert cleaned["customer_id"].tolist() == ["000012", "000013"]
    assert cleaned["country"].tolist() == ["NA", "US"]
    assert cleaned["year"].tolist() == [2024, 2025]


def test_ragged_csv_preserves_every_field_and_row(tmp_path):
    source = tmp_path / "ragged.csv"
    source.write_text("a,b\n1,2\n3,4,5,6\n7\n", encoding="utf-8")
    data, diag = load_dataset_with_diagnostics(source)
    assert len(data) == 3
    assert data.iloc[1].tolist() == ["3", "4", "5", "6"]
    assert diag.skipped_rows == 0
    assert diag.recovery_used


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "utf-32", "cp1252"])
def test_encoding_preserves_accented_values(tmp_path, encoding):
    source = tmp_path / "encoded.csv"
    source.write_text("name,city\nJosé,Zürich\n", encoding=encoding)
    data, _ = load_dataset_with_diagnostics(source)
    assert data.iloc[0].tolist() == ["José", "Zürich"]


def test_broken_quote_fails_without_partial_export(tmp_path):
    source = tmp_path / "broken.csv"
    source.write_text('a,b\n1,"unfinished\n2,3\n', encoding="utf-8")
    with pytest.raises(DatasetLoadError):
        load_dataset_with_diagnostics(source)


def test_json_nested_records_and_lists_are_preserved(tmp_path):
    source = tmp_path / "records.json"
    source.write_text(
        json.dumps(
            {
                "records": [
                    {"id": "0001", "customer": {"city": "Delhi"}, "items": [1, 2]}
                ]
            }
        )
    )
    data, _ = load_dataset_with_diagnostics(source)
    assert data.loc[0, "id"] == "0001"
    assert data.loc[0, "customer.city"] == "Delhi"
    assert json.loads(data.loc[0, "items"]) == [1, 2]


def test_jsonl_and_tsv_shared_loader(tmp_path):
    lines = tmp_path / "data.jsonl"
    lines.write_text('{"id":"001"}\n{"id":"002"}\n')
    data, _ = load_dataset_with_diagnostics(lines, max_rows=1)
    assert data["id"].tolist() == ["001"]
    tsv = tmp_path / "data.tsv"
    tsv.write_text("id\tvalue\n001\t2\n")
    data, _ = load_dataset_with_diagnostics(tsv)
    assert data.iloc[0].tolist() == ["001", "2"]


def test_xes_preserves_cases_events_and_timezones(tmp_path):
    source = tmp_path / "events.xes"
    source.write_text(
        '<log xmlns="http://www.xes-standard.org/"><trace><string key="concept:name" value="case-001"/><event><string key="concept:name" value="Pay"/><date key="time:timestamp" value="2024-01-01T10:00:00+05:30"/></event><event><string key="concept:name" value="Ship"/></event></trace></log>'
    )
    data, _ = load_dataset_with_diagnostics(source)
    assert len(data) == 2
    assert data["case:concept:name"].tolist() == ["case-001", "case-001"]
    assert data["concept:name"].tolist() == ["Pay", "Ship"]
    assert data["xes_event_index"].tolist() == [0, 1]
    assert "+05:30" in data.loc[0, "time:timestamp"]


def test_xes_rejects_entity_declarations(tmp_path):
    source = tmp_path / "unsafe.xes"
    source.write_text('<!DOCTYPE log [<!ENTITY x "text">]><log/>')
    with pytest.raises(DatasetLoadError, match="DTD"):
        load_dataset_with_diagnostics(source)


@pytest.mark.parametrize(
    "text", ["8..8", "178c", "4o8,35,783", "1.234,56", "12345678901234567890"]
)
def test_numeric_parser_retains_ambiguous_and_high_precision_tokens(text):
    assert parse_number(text) is None


def test_explicit_locale_parses_accounting_numbers():
    assert parse_number("1.234,56", ",", ".") == pytest.approx(1234.56)
    assert parse_number("(1,234.56)") == pytest.approx(-1234.56)
    assert parse_number("1,23,456") == 123456


def test_ambiguous_dates_require_locale():
    assert parse_date("03/04/2024") is None
    assert parse_date("01/02/24") is None
    assert parse_date("2024") is None
    assert parse_date("03/04/2024", dayfirst=True).month == 4
    assert parse_date("03/04/2024", dayfirst=False).month == 3


def test_invalid_tokens_are_preserved_and_routed_to_review():
    table = pd.DataFrame(
        {
            "email": ["good@example.com", "broken"],
            "amount": ["12", "12oops"],
            "date": ["2024-01-01", "03/04/2024"],
        }
    )
    rules = {"column_types": {"amount": "numeric", "date": "date"}}
    cleaned = RuleEngine(rules).clean(table).cleaned_df
    assert cleaned.loc[1, "email"] == "broken"
    assert cleaned.loc[1, "amount"] == "12oops"
    assert cleaned.loc[1, "date"] == "03/04/2024"
    accepted, review = ExportManager(rules).generate_dual_outputs(cleaned)
    assert len(accepted) == 1 and len(review) == 1


def test_default_pipeline_does_not_initialize_models(tmp_path):
    source = tmp_path / "safe.csv"
    source.write_text("id,amount\n001,12\n002,\n")
    cleaner = HybridCleaner(
        output_dir=tmp_path / "out", config={"generate_report": False}
    )
    result = cleaner.clean_file(str(source))
    assert result.success, result.error_message
    assert cleaner._ml_cleaner is None and cleaner._dl_detector is None
    assert result.review_rows == 1
    assert result.cleaned_csv_path.exists()
    assert result.strict_csv_path.exists()
    assert result.review_csv_path.exists()
    manifest = json.loads(result.powerbi_manifest_path.read_text())
    assert manifest["rows"] == manifest["accepted_rows"] + manifest["review_rows"]


def test_excel_text_never_becomes_a_formula(tmp_path):
    table = pd.DataFrame({"value": ["=1+1", "+001", "0004"]})
    _, path = save_dataset(table, tmp_path / "book", include_csv=False)
    workbook = load_workbook(path)
    assert workbook.active["A2"].data_type == "s"
    assert workbook.active["A2"].value == "=1+1"
    workbook.close()


def test_duplicate_source_indexes_do_not_multiply_review_rows():
    table = pd.DataFrame({"email": ["bad", "good@a.com", "bad"]}, index=[0, 0, 1])
    accepted, review = ExportManager().generate_dual_outputs(table)
    assert len(accepted) + len(review) == len(table)
    assert len(review) == 2


def test_header_collisions_and_non_latin_headers_survive():
    headers = unique_headers(["A", "a", "a_1", "ग्राहक", "订单"])
    assert len(set(headers)) == 5
    assert "ग्राहक" in headers and "订单" in headers


def test_no_arbitrary_row_drop_is_tolerated():
    before = pd.DataFrame({"a": [1, 2]})
    result = DatasetValidator().run_pipeline_checks(
        before, before.iloc[:1], expected_drops=0
    )
    assert not result.passed


def test_source_underscore_columns_and_duplicates_are_retained(tmp_path):
    source = tmp_path / "internal.csv"
    source.write_text("_source,amount\na,1\na,1\n")
    result = HybridCleaner(
        output_dir=tmp_path / "out", config={"generate_report": False}
    ).clean_file(str(source))
    assert result.success, result.error_message
    cleaned = pd.read_csv(result.cleaned_csv_path)
    assert "source" in cleaned.columns and len(cleaned) == 2


def test_no_model_modules_imported_in_cli_help(tmp_path):
    import subprocess

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import run_cleaner,sys; assert 'src.deep_learning' not in sys.modules; assert 'src.classical_ml' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("extension", ["parquet", "feather", "xlsx"])
def test_real_file_format_adapters_preserve_text_ids(tmp_path, extension):
    source = tmp_path / ("sample." + extension)
    table = pd.DataFrame({"id": ["001", "002"], "amount": [1.25, 2.5]})
    if extension == "parquet":
        table.to_parquet(source, index=False)
    elif extension == "feather":
        table.to_feather(source)
    else:
        table.to_excel(source, index=False)
    loaded, _ = load_dataset_with_diagnostics(source)
    assert loaded["id"].tolist() == ["001", "002"]
    assert len(load_dataset_with_diagnostics(source, max_rows=1)[0]) == 1


def test_nested_parquet_cells_do_not_break_profiling(tmp_path):
    source = tmp_path / "nested.parquet"
    pd.DataFrame({"id": ["001", "002"], "items": [[1, 2], [3]]}).to_parquet(
        source, index=False
    )
    loaded, _ = load_dataset_with_diagnostics(source)
    assert json.loads(loaded.loc[0, "items"]) == [1, 2]
    result = HybridCleaner(
        output_dir=tmp_path / "out", config={"generate_report": False}
    ).clean_file(str(source))
    assert result.success, result.error_message


def test_failed_excel_export_does_not_leave_partial_csv(tmp_path, monkeypatch):
    import src.utils as module

    def fail(*args, **kwargs):
        raise ValueError("Unrepresentable workbook")

    monkeypatch.setattr(module, "_save_formatted_excel", fail)
    with pytest.raises(ValueError, match="workbook"):
        ExportManager({"include_excel": True}).export(
            pd.DataFrame({"a": [1]}), tmp_path / "broken"
        )
    assert list(tmp_path.iterdir()) == []


def test_declared_empty_required_column_is_retained_for_review(tmp_path):
    source = tmp_path / "required.csv"
    source.write_text("id,amount\n001,\n002,\n")
    result = HybridCleaner(
        output_dir=tmp_path / "out",
        config={
            "generate_report": False,
            "rules": {"column_types": {"amount": "numeric"}},
            "export": {"required_columns": ["amount"]},
        },
    ).clean_file(str(source))
    assert result.success, result.error_message
    assert result.accepted_rows == 0 and result.review_rows == 2
    assert "amount" in pd.read_csv(result.cleaned_csv_path).columns


def test_locale_conversion_and_date_parts_complete_handoff(tmp_path):
    source = tmp_path / "locale.csv"
    source.write_text(
        "id;amount;order_date\n001;1.234,56;03/04/2024\n002;2.345,67;04/05/2024\n"
    )
    config = {
        "load": {"delimiter": ";"},
        "rules": {
            "column_types": {
                "amount": {
                    "type": "numeric",
                    "decimal_separator": ",",
                    "thousands_separator": ".",
                },
                "order_date": {"type": "date", "dayfirst": True},
            }
        },
        "derive_date_parts": ["order_date"],
        "generate_report": False,
    }
    result = HybridCleaner(config, tmp_path / "out").clean_file(str(source))
    assert result.success, result.error_message
    assert result.accepted_rows == 2
    cleaned = pd.read_csv(result.cleaned_csv_path, dtype={"id": str})
    assert cleaned["amount"].tolist() == pytest.approx([1234.56, 2345.67])
    assert cleaned["order_date_month"].tolist() == [4, 5]


def test_report_escapes_dataset_content(tmp_path):
    source = tmp_path / "markup.csv"
    source.write_text("<script>alert(1)</script>,value\nhello,1\n")
    result = HybridCleaner({"report_formats": ["html"]}, tmp_path / "out").clean_file(
        str(source)
    )
    assert result.success, result.error_message
    html = result.report_path.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html


def test_xes_global_defaults_and_gzip(tmp_path):
    import gzip

    source = tmp_path / "global.xes.gz"
    content = '<log><global scope="event"><string key="lifecycle:transition" value="complete"/></global><trace><event><string key="concept:name" value="Pay"/></event></trace></log>'
    with gzip.open(source, "wt", encoding="utf-8") as stream:
        stream.write(content)
    loaded, _ = load_dataset_with_diagnostics(source)
    assert loaded.loc[0, "lifecycle:transition"] == "complete"


def test_full_unicode_joiners_are_preserved():
    from src.value_parsers import repair_unicode

    assert repair_unicode("क्\u200dष") == "क्\u200dष"
