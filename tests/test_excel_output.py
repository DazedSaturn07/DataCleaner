"""
tests/test_excel_output.py
Verifies Excel export properties such as filters being disabled by default.
"""

import pandas as pd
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
