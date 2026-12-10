"""Export the complete table and a reviewable partition for Power BI preparation."""

import json
from collections import Counter
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

from .parsing import normalize_header, parse_date, parse_number
from .type_classifier import classify_majority_type
from .utils import get_logger, save_dataset


class ExportManager:
    def __init__(self, config=None):
        self.config = config or {}
        self.logger = get_logger()
        self.row_issues = {}
        self.column_types = self.config.get("column_types", {})

    def generate_dual_outputs(self, df):
        if not df.columns.is_unique:
            raise ValueError("Export requires unique headers")
        required = {
            normalize_header(c) for c in self.config.get("required_columns", [])
        }
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Required columns are absent: {sorted(missing)}")
        # Work by position so repeated source indexes cannot multiply exported rows.
        table = df.reset_index(drop=True)
        time_columns = set(df.attrs.get("cleaniq_time_columns", []))
        minimum_issues = self.config.get("exclude_rows_min_issues")
        exclusion_columns = (
            {
                normalize_header(col)
                for col in self.config.get("exclude_rows_columns", [])
            }
            if minimum_issues is not None
            else set()
        )
        if missing := exclusion_columns - set(table.columns):
            raise ValueError(f"Row exclusion columns are absent: {sorted(missing)}")
        reasons = [[] for _ in range(len(table))]

        def mark(mask, reason):
            flags = (
                pd.Series(mask, index=table.index).fillna(False).to_numpy(dtype=bool)
            )
            for pos in np.flatnonzero(flags):
                reasons[pos].append(reason)

        for col in table.columns:
            series = table[col]
            spec = self.column_types.get(col, {})
            spec = {"type": spec} if isinstance(spec, str) else spec
            target = spec.get("type", classify_majority_type(series)["target_type"])
            check_for_exclusion = minimum_issues is not None and (
                not exclusion_columns or col in exclusion_columns
            )
            if (
                col in required
                or (check_for_exclusion and col not in time_columns)
                or (
                    self.config.get("strict_remove_unresolved_null_rows", True)
                    and col not in time_columns
                    and target not in {"free_text", "unknown"}
                )
            ):
                mark(series.isna(), f"{col}: unresolved_null")
            if check_for_exclusion:
                markers = series.map(
                    lambda value: (
                        isinstance(value, str)
                        and value.strip().upper() in {"", "ERROR", "UNKNOWN"}
                    )
                )
                mark(markers, f"{col}: missing_or_error_marker")
            if target in {"numeric", "integer"}:
                decimal = spec.get(
                    "decimal_separator", self.config.get("decimal_separator", ".")
                )
                thousands = spec.get(
                    "thousands_separator", self.config.get("thousands_separator", ",")
                )
                numbers = series.map(lambda v: parse_number(v, decimal, thousands))
                valid = numbers.notna()
                if target == "integer":
                    valid &= numbers.map(
                        lambda n: (
                            n is not None and not pd.isna(n) and float(n).is_integer()
                        )
                    )
                mark(series.notna() & ~valid, f"{col}: invalid_numeric")
            elif target in {"date", "datetime"}:
                valid = series.map(
                    lambda v: (
                        parse_date(
                            v,
                            spec.get("dayfirst", self.config.get("dayfirst")),
                            spec.get("format"),
                        )
                        is not None
                    )
                )
                mark(series.notna() & ~valid, f"{col}: ambiguous_or_invalid_date")
            elif target == "email":
                valid = series.astype(str).str.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
                mark(series.notna() & ~valid, f"{col}: invalid_email")
            elif target == "phone":
                valid = series.astype(str).str.match(r"^\+?\d{7,15}$")
                mark(series.notna() & ~valid, f"{col}: invalid_phone")
            elif target == "boolean":
                valid = (
                    series.astype(str)
                    .str.lower()
                    .isin(
                        {
                            "true",
                            "false",
                            "1",
                            "0",
                            "yes",
                            "no",
                            "y",
                            "n",
                            "t",
                            "f",
                            "on",
                            "off",
                        }
                    )
                )
                mark(series.notna() & ~valid, f"{col}: invalid_boolean")
            if col.startswith("recovered_field_"):
                mark(series.notna(), f"{col}: recovered_extra_field")
        self.exclusion_mask = np.zeros(len(table), dtype=bool)
        if minimum_issues is not None:
            for pos, issues in enumerate(reasons):
                affected_fields = {issue.rpartition(": ")[0] for issue in issues}
                if exclusion_columns:
                    affected_fields &= exclusion_columns
                self.exclusion_mask[pos] = len(affected_fields) >= minimum_issues
        keys = [normalize_header(c) for c in self.config.get("key_columns", [])]
        if keys:
            if set(keys) - set(table.columns):
                raise ValueError("Configured key columns are absent")
            mark(table.duplicated(subset=keys, keep=False), "duplicate_business_key")
        for pos, source_index in enumerate(df.index):
            reasons[pos].extend(self.row_issues.get(source_index, []))
        review_mask = pd.Series([bool(items) for items in reasons], index=table.index)
        strict = table.loc[~review_mask].copy()
        review = table.loc[review_mask].copy()
        self.review_reasons = dict(
            Counter(
                reason for row in reasons for reason in dict.fromkeys(row)
            ).most_common()
        )
        if self.config.get("add_review_metadata", True):
            for name, values in (
                (
                    "cleaniq_review_status",
                    np.where(
                        self.exclusion_mask[review.index],
                        "excluded_from_cleaned",
                        "review_required",
                    ),
                ),
                (
                    "cleaniq_review_issues",
                    ["; ".join(dict.fromkeys(reasons[pos])) for pos in review.index],
                ),
            ):
                while name in review.columns:
                    name += "_meta"
                review[name] = values
        assert len(strict) + len(review) == len(df)
        return strict, review

    def export(self, df, output_base):
        from tempfile import TemporaryDirectory

        output_base = Path(output_base)
        output_base.parent.mkdir(parents=True, exist_ok=True)
        promoted = []
        with TemporaryDirectory(
            prefix=".cleaniq-export-", dir=output_base.parent
        ) as staging:
            results = self._export_into(df, Path(staging) / output_base.name)
            paths = {
                key: output_base.parent / value.name
                for key, value in results.items()
                if isinstance(value, Path)
            }
            if any(path.exists() for path in paths.values()):
                raise ValueError("Output files already exist")
            if "manifest" in results:
                manifest_path = results["manifest"]
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["files"] = {
                    key: str(path) for key, path in paths.items() if key != "manifest"
                }
                manifest_path.write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            try:
                for key, path in paths.items():
                    results[key].replace(path)
                    promoted.append(path)
                    results[key] = path
            except OSError:
                for path in promoted:
                    path.unlink(missing_ok=True)
                raise
            return results

    def _export_into(self, df, output_base):
        mode = self.config.get("export_mode", "both")
        if mode not in {"both", "single"}:
            raise ValueError("export_mode must be 'both' or 'single'")
        include_csv = self.config.get("include_csv", True)
        include_excel = self.config.get("include_excel", False)
        options = {
            "include_csv": include_csv,
            "include_excel": include_excel,
            "excel_enable_filters": self.config.get("excel_enable_filters", False),
        }
        strict, review = self.generate_dual_outputs(df)
        excluded = int(self.exclusion_mask.sum())
        cleaned_export = df.iloc[~self.exclusion_mask] if excluded else df
        results = {
            "strict_row_count": len(strict),
            "review_row_count": len(review),
            "excluded_row_count": excluded,
        }
        results["csv"], results["excel"] = save_dataset(
            cleaned_export, output_base, **options
        )
        if mode == "both":
            results["strict_csv"], results["strict_excel"] = save_dataset(
                strict, output_base.with_name(output_base.name + "_accepted"), **options
            )
            results["review_csv"], results["review_excel"] = save_dataset(
                review, output_base.with_name(output_base.name + "_review"), **options
            )
        if not self.config.get("include_powerbi_manifest", True):
            return results
        manifest = {
            "rows": len(df),
            "accepted_rows": len(strict),
            "review_rows": len(review),
            "cleaned_export_rows": len(cleaned_export),
            "excluded_rows": excluded,
            "files": {
                key: str(value)
                for key, value in results.items()
                if isinstance(value, Path)
            },
            "columns": [],
            "notes": [
                "Review is required before business use. Accepted rows only pass configured checks.",
                "Set identifier columns to Text in Power Query before automatic type detection.",
                "Preserve timezone offsets or explicitly convert to UTC before modelling.",
                "CSV does not carry types. Apply the suggested types in Power Query and reconcile totals.",
            ],
        }
        if excluded:
            manifest["notes"].append(
                "Excluded rows are omitted from the cleaned export and counted in review."
            )
        for col in df.columns:
            series = df[col]
            target = classify_majority_type(series)["target_type"]
            spec = self.column_types.get(col, {})
            target = spec if isinstance(spec, str) else spec.get("type", target)
            suggested = {
                "id": "Text",
                "phone": "Text",
                "email": "Text",
                "numeric": "Decimal Number",
                "integer": "Whole Number",
                "date": "Date",
                "time": "Time",
                "datetime": "Date/Time",
                "boolean": "True/False",
            }.get(target, "Text")
            if pd.api.types.is_integer_dtype(series) and target not in {"id", "phone"}:
                suggested = "Whole Number"
            elif col in df.attrs.get("cleaniq_time_columns", []):
                # A zoned time must stay text so Power Query keeps the offset.
                suggested = (
                    "Time"
                    if all(isinstance(value, time) for value in series.dropna())
                    else "Text"
                )
            manifest["columns"].append(
                {
                    "name": str(col),
                    "dtype": str(series.dtype),
                    "suggested_power_query_type": suggested,
                    "null_count": int(cleaned_export[col].isna().sum()),
                }
            )
        path = output_base.with_name(output_base.name + "_powerbi.json")
        path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        results["manifest"] = path
        return results
