import json

import pandas as pd

from src.cleaner import HybridCleaner
import pytest

from src.export_manager import ExportManager


def test_row_exclusion_counts_distinct_selected_fields(tmp_path):
    source = tmp_path / "sales.csv"
    source.write_text(
        "id,transaction_date,payment_method,total_spent\n"
        "001,ERROR,Cash,12\n"
        "002,ERROR,unknown,12\n"
        "003,2024-01-03,,12\n"
        "004,2024-01-04,Cash,ERROR\n"
        "005,2024-01-05,Cash,12\n"
        "006,2024-01-06,Cash,12\n",
        encoding="utf-8",
    )
    result = HybridCleaner(
        {
            "export": {
                "exclude_rows_min_issues": 2,
                "exclude_rows_columns": ["Transaction Date", "Payment Method"],
            },
            "report_formats": ["html", "json"],
        },
        tmp_path / "out",
    ).clean_file(str(source))
    assert result.success, result.error_message
    assert result.excluded_rows == 1
    cleaned = pd.read_csv(result.cleaned_csv_path, dtype={"id": str})
    review = pd.read_csv(result.review_csv_path, dtype={"id": str})
    assert cleaned["id"].tolist() == ["001", "003", "004", "005", "006"]
    assert (
        review.loc[review["id"] == "002", "cleaniq_review_status"].item()
        == "excluded_from_cleaned"
    )
    assert (
        review.loc[review["id"] == "001", "cleaniq_review_status"].item()
        == "review_required"
    )
    audit = json.loads(result.audit_json_path.read_text(encoding="utf-8"))
    manifest = json.loads(result.powerbi_manifest_path.read_text(encoding="utf-8"))
    assert audit["summary"]["excluded_rows"] == manifest["excluded_rows"] == 1
    assert (
        audit["summary"]["cleaned_export_rows"] == manifest["cleaned_export_rows"] == 5
    )
    assert "1 row excluded" in result.report_path.read_text(encoding="utf-8")


def test_review_output_has_issue_metadata_for_majority_email_column():
    df = pd.DataFrame(
        {
            "email": ["a@test.com", "b@test.com", "c@test.com", None, "bad_email"],
            "notes": ["ok", None, None, None, "needs review"],
        }
    )

    strict_df, review_df = ExportManager(
        {"add_review_metadata": True}
    ).generate_dual_outputs(df)

    assert len(strict_df) == 3
    assert len(review_df) == 2
    assert "cleaniq_review_status" in review_df.columns
    assert "cleaniq_review_issues" in review_df.columns
    assert "email: unresolved_null" in review_df["cleaniq_review_issues"].tolist()
    assert "email: invalid_email" in review_df["cleaniq_review_issues"].tolist()


def test_optional_text_nulls_do_not_force_review_output():
    df = pd.DataFrame(
        {
            "email": ["a@test.com", "b@test.com", "c@test.com"],
            "notes": ["ok", None, "still safe"],
        }
    )

    strict_df, review_df = ExportManager(
        {"add_review_metadata": True}
    ).generate_dual_outputs(df)

    assert len(strict_df) == 3
    assert len(review_df) == 0


def test_export_manager_respects_single_excel_only_selection(tmp_path):
    df = pd.DataFrame({"name": ["Alice"], "amount": [1]})
    results = ExportManager(
        {
            "export_mode": "single",
            "include_csv": False,
            "include_excel": True,
        }
    ).export(df, tmp_path / "cleaned")

    assert results["csv"] is None
    assert results["excel"] == tmp_path / "cleaned.xlsx"
    assert not (tmp_path / "cleaned.csv").exists()
    assert (tmp_path / "cleaned.xlsx").exists()


def test_export_manager_rejects_no_output_formats(tmp_path):
    df = pd.DataFrame({"name": ["Alice"]})
    with pytest.raises(ValueError, match="At least one output format"):
        ExportManager(
            {
                "export_mode": "single",
                "include_csv": False,
                "include_excel": False,
            }
        ).export(df, tmp_path / "cleaned")
