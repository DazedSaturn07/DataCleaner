"""
tests/test_excel_output.py
Verifies Excel export properties such as filters being disabled by default.
"""

from datetime import datetime, time

import pandas as pd
from src.cleaner import HybridCleaner
from src.utils import save_dataset
import openpyxl


def test_excel_no_header_dropdown_by_default(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    base_path = tmp_path / "test_excel"
    csv_path, excel_path = save_dataset(
        df, base_path, include_excel=True, excel_enable_filters=False
    )

    assert excel_path.exists()
    wb = openpyxl.load_workbook(excel_path)
    ws = wb.active

    # auto_filter.ref should be None when excel_enable_filters is False
    assert ws.auto_filter.ref is None


def test_excel_header_dropdown_when_enabled(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    base_path = tmp_path / "test_excel_enabled"
    csv_path, excel_path = save_dataset(
        df, base_path, include_excel=True, excel_enable_filters=True
    )

    assert excel_path.exists()
    wb = openpyxl.load_workbook(excel_path)
    ws = wb.active

    assert ws.auto_filter.ref is not None


def test_excel_sizes_late_values_and_wrapped_rows(tmp_path):
    df = pd.DataFrame({"note": ["short"] * 201 + ["long " * 25]})
    _, path = save_dataset(df, tmp_path / "width", include_csv=False)
    with path.open("rb") as stream:
        wb = openpyxl.load_workbook(stream)
        ws = wb.active
        assert ws.column_dimensions["A"].width == 60
        assert ws["A203"].alignment.wrap_text
        assert ws.row_dimensions[203].height > ws.sheet_format.defaultRowHeight


def test_timestamp_split_preserves_explicit_midnight_and_offsets(tmp_path):
    source = tmp_path / "transactions.csv"
    source.write_text(
        "id,transaction_date,amount\n"
        "01,2024-01-02,10\n"
        "02,2024-01-03T00:00:00,20\n"
        "03,2024-01-04T09:30:00+05:30,30\n"
        "04,ERROR,ERROR\n"
        "05,2024-01-05,40\n",
        encoding="utf-8",
    )
    result = HybridCleaner(
        {
            "generate_report": False,
            "export": {"include_csv": False, "include_excel": True},
        },
        tmp_path / "out",
    ).clean_file(str(source))

    assert result.success, result.error_message
    assert result.accepted_rows == 4
    assert result.review_rows == 1
    with result.cleaned_excel_path.open("rb") as stream:
        ws = openpyxl.load_workbook(stream).active
        assert ws["B2"].value == datetime(2024, 1, 2)
        assert ws["B2"].number_format == "yyyy-mm-dd"
        assert ws["C1"].value == "transaction_date_time"
        assert ws["C2"].value is None
        assert ws["C3"].value == time(0)
        assert ws["C4"].value == "09:30:00+05:30"
        assert ws["B5"].value == ws["D5"].value == "ERROR"
        assert ws["D2"].value == 10
        assert ws.auto_filter.ref is None


def test_excel_input_date_format_preserves_date_only_precision(tmp_path):
    source = tmp_path / "input.xlsx"
    original = openpyxl.Workbook()
    original.active.append(["id", "transaction_date"])
    original.active.append(["01", datetime(2024, 1, 2)])
    original.active["B2"].number_format = "yyyy-mm-dd"
    original.save(source)
    result = HybridCleaner(
        {
            "generate_report": False,
            "export": {"include_csv": False, "include_excel": True},
        },
        tmp_path / "out",
    ).clean_file(str(source))
    assert result.success, result.error_message
    with result.cleaned_excel_path.open("rb") as stream:
        ws = openpyxl.load_workbook(stream).active
        assert ws.max_column == 2
        assert ws["B2"].number_format == "yyyy-mm-dd"
