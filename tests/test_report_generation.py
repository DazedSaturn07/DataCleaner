import shutil
from pathlib import Path
from uuid import uuid4

import pandas as pd

from src.cleaner import HybridCleaner


def _workspace_tmp(name: str) -> Path:
    path = Path("Archive/verification/work") / f"{name}_{uuid4().hex}"
    path.mkdir(parents=True)
    return path


def test_cleaner_generates_markdown_report_when_enabled():
    work_dir = _workspace_tmp("report_generation")
    try:
        input_csv = work_dir / "dirty.csv"
        pd.DataFrame(
            {
                "name": [" Alice ", "Bob"],
                "amount": [1, 2],
            }
        ).to_csv(input_csv, index=False)

        cleaner = HybridCleaner(
            output_dir=work_dir / "out",
            config={
                "apply_ml": False,
                "apply_dl": False,
                "apply_validation": False,
                "generate_report": False,
                "generate_markdown_report": True,
                "export": {"export_mode": "single"},
            },
        )

        result = cleaner.clean_file(str(input_csv), output_name="dirty_cleaned")

        assert result.success
        assert result.report_path is None
        assert result.markdown_report_path is not None
        assert result.markdown_report_path.exists()

        report_text = result.markdown_report_path.read_text(encoding="utf-8")
        assert "CleanIq - Data Cleaning Report" in report_text
        assert "dirty.csv" in report_text
        assert "Actions Performed" in report_text
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def test_cleaner_respects_selected_report_and_output_formats():
    work_dir = _workspace_tmp("report_format_selection")
    try:
        input_csv = work_dir / "dirty.csv"
        pd.DataFrame(
            {
                "name": [" Alice ", "Bob"],
                "amount": [1, 2],
            }
        ).to_csv(input_csv, index=False)

        cleaner = HybridCleaner(
            output_dir=work_dir / "out",
            config={
                "apply_ml": False,
                "apply_dl": False,
                "apply_validation": False,
                "generate_report": True,
                "report_formats": ["html"],
                "generate_markdown_report": False,
                "export": {
                    "export_mode": "single",
                    "include_csv": True,
                    "include_excel": False,
                    "include_powerbi_manifest": False,
                },
            },
        )

        result = cleaner.clean_file(str(input_csv), output_name="dirty_cleaned")
        output_files = {path.name for path in (work_dir / "out").iterdir()}

        assert result.success
        assert result.cleaned_csv_path is not None
        assert result.cleaned_excel_path is None
        assert result.report_path is not None
        assert result.markdown_report_path is None
        assert output_files == {"dirty_cleaned.csv", "dirty_cleaned_report.html"}
        report = result.report_path.read_text(encoding="utf-8")
        assert "Passed configured checks" in report
        assert 'href="dirty_cleaned.csv"' in report
        assert "Power BI manifest" not in report
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
