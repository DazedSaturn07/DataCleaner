import pandas as pd
import pytest

from src.export_manager import ExportManager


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
