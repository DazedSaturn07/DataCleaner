import unittest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil
import openpyxl
import json
from src.cleaner import HybridCleaner
from src.utils import save_dataset


class TestSaaSUpgrade(unittest.TestCase):
    def setUp(self):
        temp_root = Path("Archive/verification/work")
        temp_root.mkdir(parents=True, exist_ok=True)
        self.test_dir = Path(tempfile.mkdtemp(dir=temp_root))
        self.output_dir = self.test_dir / "output"
        self.output_dir.mkdir()

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_excel_no_header_dropdown(self):
        """Verify Excel output doesn't have auto-filters by default."""
        df = pd.DataFrame({"A": [1, 2, 3], "B": ["x", "y", "z"]})
        excel_path = self.output_dir / "test_filters.xlsx"
        # Using utils.save_dataset which we updated
        save_dataset(
            df,
            self.output_dir / "test_filters",
            include_excel=True,
            excel_enable_filters=False,
        )

        wb = openpyxl.load_workbook(excel_path)
        ws = wb.active
        self.assertIsNone(
            ws.auto_filter.ref, "Excel auto-filter should be None by default"
        )

    def test_salary_word_numbers_converted(self):
        """Verify word-based numbers are converted."""
        df = pd.DataFrame(
            {
                "name": ["John", "Jane", "Doe"],
                "salary": ["sixty thousand", "2.5 lakh", "TEN MILLION"],
            }
        )
        cleaner = HybridCleaner(output_dir=self.output_dir)
        # We need a majority of numeric-like values for the classifier to trigger the word-number fix
        # Or just test the rule engine directly
        cleaner.rule_engine.config.update(
            convert_word_numbers=True, split_packed_columns=True
        )
        rule_result = cleaner.rule_engine.clean(df)
        cleaned_df = rule_result.cleaned_df

        # 'sixty thousand' -> 60000.0
        # '2.5 lakh' -> 250000.0
        # 'TEN MILLION' -> 10000000.0
        self.assertEqual(float(cleaned_df.loc[0, "salary"]), 60000.0)
        self.assertEqual(float(cleaned_df.loc[1, "salary"]), 250000.0)
        self.assertEqual(float(cleaned_df.loc[2, "salary"]), 10000000.0)

    def test_spoken_phone_digits_converted(self):
        """Verify spoken digits are converted."""
        df = pd.DataFrame(
            {
                "name": ["Alice", "Bob"],
                "phone": ["nine eight seven 654 3210", "+1 nine zero nine"],
            }
        )
        cleaner = HybridCleaner(output_dir=self.output_dir)
        cleaner.rule_engine.config.update(
            convert_word_numbers=True, split_packed_columns=True
        )
        rule_result = cleaner.rule_engine.clean(df)
        cleaned_df = rule_result.cleaned_df

        # Allow either string or numeric (since coercion might still happen or be desired for storage)
        actual_phone = str(cleaned_df.loc[0, "phone"])
        self.assertEqual(actual_phone, "9876543210")
        self.assertEqual(cleaned_df.loc[1, "phone"], "+1909")

    def test_unicode_repair_safely(self):
        """Verify zero-width spaces and control chars are removed."""
        # \u200b is zero-width space
        df = pd.DataFrame({"text": ["Hello\u200bWorld", "Clean\x00Data"]})
        cleaner = HybridCleaner(output_dir=self.output_dir)
        cleaner.rule_engine.config.update(
            convert_word_numbers=True, split_packed_columns=True
        )
        rule_result = cleaner.rule_engine.clean(df)
        cleaned_df = rule_result.cleaned_df

        self.assertEqual(cleaned_df.loc[0, "text"], "HelloWorld")
        self.assertEqual(cleaned_df.loc[1, "text"], "CleanData")

    def test_delimiter_packed_rows_split(self):
        """Verify packed rows are split."""
        # Dataset where 'data' column is clearly packed with ';'
        df = pd.DataFrame({"id": [1, 2, 3], "data": ["A;B;C", "D;E;F", "G;H;I"]})
        cleaner = HybridCleaner(output_dir=self.output_dir)
        cleaner.rule_engine.config.update(
            convert_word_numbers=True, split_packed_columns=True
        )
        rule_result = cleaner.rule_engine.clean(df)
        cleaned_df = rule_result.cleaned_df

        self.assertIn("data_1", cleaned_df.columns)
        self.assertIn("data_2", cleaned_df.columns)
        self.assertIn("data_3", cleaned_df.columns)
        self.assertNotIn("data", cleaned_df.columns)
        self.assertEqual(cleaned_df.loc[0, "data_1"], "A")

    def test_dual_output_strict_vs_review(self):
        """Verify strict file has no nulls and review file has them."""
        # A column with majority numbers but one null
        df = pd.DataFrame(
            {"name": ["A", "B", "C", "D", "E"], "age": [25, 30, np.nan, 35, 40]}
        )
        cleaner = HybridCleaner(
            output_dir=self.output_dir,
            config={"apply_ml": False, "export": {"export_mode": "both"}},
        )

        # Run through the full clean_file pipeline (mocking a file load/save)
        input_csv = self.test_dir / "test_nulls.csv"
        df.to_csv(input_csv, index=False)

        result = cleaner.clean_file(str(input_csv))

        if not result.success:
            print(f"Cleaner Error: {result.error_message}")
            if hasattr(result, "exception"):
                print(f"Exception: {result.exception}")

        self.assertTrue(result.success)
        self.assertIsNotNone(result.strict_csv_path)
        self.assertIsNotNone(result.review_csv_path)

        strict_df = pd.read_csv(result.strict_csv_path)
        review_df = pd.read_csv(result.review_csv_path)

        self.assertEqual(len(strict_df), 4)
        self.assertEqual(len(review_df), 1)
        self.assertTrue(strict_df["age"].notna().all())
        self.assertTrue(review_df["age"].isna().all())

    def test_saas_json_export_schema(self):
        """Verify JSON report schema includes all new fields."""
        df = pd.DataFrame({"A": [1, 2, 3]})
        input_csv = self.test_dir / "test_json.csv"
        df.to_csv(input_csv, index=False)

        cleaner = HybridCleaner(output_dir=self.output_dir)
        result = cleaner.clean_file(str(input_csv))
        self.assertTrue(result.success, result.error_message)

        # Find the JSON report
        json_report_path = list(self.output_dir.glob("*_report.json"))[0]
        with open(json_report_path, "r") as f:
            content = f.read()
            try:
                data = json.loads(content)
            except json.JSONDecodeError as e:
                print(f"JSON Error: {e}")
                print(f"JSON Content:\n{content}")
                raise e

        self.assertIn("summary", data)
        self.assertIn("strict_rows", data["summary"])
        self.assertIn("review_rows", data["summary"])
        self.assertIn("actions", data)
        if len(data["actions"]) > 0:
            self.assertIn("operation_id", data["actions"][0])
            self.assertIn("confidence", data["actions"][0])


if __name__ == "__main__":
    unittest.main()
