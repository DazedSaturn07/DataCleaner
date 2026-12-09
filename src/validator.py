"""
Data Validator for the Hybrid Intelligent Dataset Cleaner.

Flags suspicious values for review and never deletes data:
- numeric range rules matched on column-name words
- date logic (future birth/order dates, dates before 1900)
- cross-column consistency (start <= end, min <= max)
- case variants in categories and mixed number formats (informational)

Also provides the pipeline safety checks that reconcile input and output.
"""

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from .parsing import DATE_NAME_HINTS, date_share, name_has_hint, normalize_header
from .utils import get_logger, infer_column_type


def _select_series(df: pd.DataFrame, col: Any) -> pd.Series:
    """Return a single Series for a column name, even if duplicate names exist."""
    data = df[col]
    return data if isinstance(data, pd.Series) else data.iloc[:, 0]


def _name_tokens(name: Any) -> List[str]:
    return [t for t in re.split(r"[^0-9a-z]+", normalize_header(name)) if t]


def _as_datetimes(series: pd.Series) -> pd.Series:
    """Datetime view of a column (UTC for timezone-aware values); invalid -> NaT."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.tz_convert("UTC") if series.dt.tz is not None else series
    parsed = pd.to_datetime(series, errors="coerce", format="ISO8601", utc=True)
    has_offset = series.astype(str).str.contains(r"(?:[+-]\d{2}:?\d{2}|Z)$", regex=True)
    # Naive text dates stay naive so they compare with naive dates.
    return parsed if has_offset.any() else parsed.dt.tz_localize(None)


def _is_date_column(name: Any, series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    hinted = name_has_hint(name, DATE_NAME_HINTS) or bool(
        set(_name_tokens(name)) & DATE_COLUMN_TOKENS
    )
    return hinted and date_share(series) >= 0.5


def _now_like(values: pd.Series) -> pd.Timestamp:
    tz = getattr(values.dt, "tz", None)
    return pd.Timestamp.now(tz=tz)


# ============================================================================
# DATA CLASSES
# ============================================================================
@dataclass
class ValidationIssue:
    """Record of a single validation issue."""

    issue_type: str  # 'range', 'date_logic', 'consistency', 'format'
    column: str
    row_indices: List[Any]
    description: str
    severity: str = "warning"  # 'warning', 'error', 'info'
    suggested_fix: Optional[str] = None


@dataclass
class ValidationResult:
    """Result of data validation."""

    is_valid: bool
    total_issues: int
    issues_by_type: Dict[str, int]
    issues: List[ValidationIssue]
    validated_columns: List[str]
    validation_timestamp: str


# Words that mark a column as a date (with value evidence) or a date that
# should not lie in the future.
DATE_COLUMN_TOKENS = {
    "date",
    "time",
    "timestamp",
    "created",
    "updated",
    "modified",
    "born",
    "birth",
    "dob",
    "start",
    "end",
    "expires",
    "expiry",
    "due",
    "added",
    "joined",
    "registered",
    "purchased",
    "ordered",
}
NO_FUTURE_TOKENS = {
    "birth",
    "born",
    "dob",
    "created",
    "added",
    "joined",
    "registered",
    "purchased",
    "ordered",
    "order",
    "purchase",
}


# ============================================================================
# DATA VALIDATOR CLASS
# ============================================================================
class DataValidator:
    """
    Flags (never deletes) impossible or inconsistent values. Every flagged row
    index is kept, so all affected rows are routed to the review output.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.logger = get_logger()
        self.config = config or {}
        self.issues: List[ValidationIssue] = []

        # Range rules: a column matches when its name contains the word, e.g.
        # "age" or "customer_age" (not "page" or "average").
        self.rules: Dict[str, tuple] = {
            "age": (0, 150),
            "year": (1900, datetime.now().year + 10),
            "month": (1, 12),
            "day": (1, 31),
            "percentage": (0, 100),
            "percent": (0, 100),
            "pct": (0, 100),
            "quantity": (0, None),
            "qty": (0, None),
            "count": (0, None),
            "price": (0, None),
            "amount": (0, None),
            "weight": (0, None),
            "height": (0, None),
        }
        self.date_pairs = [
            ("start_date", "end_date"),
            ("start", "end"),
            ("from_date", "to_date"),
            ("begin_date", "finish_date"),
            ("created", "updated"),
            ("created_at", "updated_at"),
            ("birth_date", "death_date"),
            ("hire_date", "termination_date"),
            ("order_date", "delivery_date"),
        ]
        if "rules" in self.config:
            self.rules.update(
                {str(k).lower(): tuple(v) for k, v in self.config["rules"].items()}
            )
        if "date_pairs" in self.config:
            self.date_pairs.extend(tuple(pair) for pair in self.config["date_pairs"])

    def validate(self, df: pd.DataFrame) -> ValidationResult:
        """Run all validation checks on the DataFrame."""
        self.logger.info("[bold cyan]Running data validation checks...[/]")
        self.issues = []

        self._validate_numeric_ranges(df)
        self._validate_dates(df)
        self._validate_cross_column_consistency(df)
        self._validate_categorical_consistency(df)
        self._detect_format_issues(df)

        issues_by_type: Dict[str, int] = {}
        for issue in self.issues:
            issues_by_type[issue.issue_type] = (
                issues_by_type.get(issue.issue_type, 0) + 1
            )

        result = ValidationResult(
            is_valid=not self.issues,
            total_issues=len(self.issues),
            issues_by_type=issues_by_type,
            issues=self.issues,
            validated_columns=[str(c) for c in df.columns],
            validation_timestamp=datetime.now().isoformat(),
        )
        self.logger.info(f"  Validation complete: {result.total_issues} issues found")
        return result

    def _matching_rule(self, name: Any) -> Optional[tuple]:
        tokens = _name_tokens(name)
        joined = "_".join(tokens)
        for pattern, (min_val, max_val) in self.rules.items():
            if pattern in tokens or (("_" in pattern) and pattern in joined):
                return pattern, min_val, max_val
        return None

    def _validate_numeric_ranges(self, df: pd.DataFrame):
        """Flag impossible values such as negative ages or months above 12."""
        for col_idx, raw_col in enumerate(df.columns):
            rule = self._matching_rule(raw_col)
            if rule is None:
                continue
            series = df.iloc[:, col_idx]
            if pd.api.types.is_bool_dtype(
                series
            ) or pd.api.types.is_datetime64_any_dtype(series):
                continue
            values = pd.to_numeric(series, errors="coerce").astype(float)
            _pattern, min_val, max_val = rule
            mask = pd.Series(False, index=series.index)
            if min_val is not None:
                mask |= values < min_val
            if max_val is not None:
                mask |= values > max_val
            mask &= values.notna()
            if not mask.any():
                continue
            col_name = str(raw_col)
            low = "-∞" if min_val is None else min_val
            high = "∞" if max_val is None else max_val
            self.issues.append(
                ValidationIssue(
                    issue_type="range",
                    column=col_name,
                    row_indices=series.index[mask.to_numpy()].tolist(),
                    description=f"Found {int(mask.sum())} values outside expected range [{low}, {high}]",
                    severity="warning",
                    suggested_fix=f"Review values in '{col_name}' for data entry errors",
                )
            )

    def _validate_dates(self, df: pd.DataFrame):
        """Flag future dates in birth/creation/order columns and dates before 1900."""
        for col_idx, col in enumerate(df.columns):
            series = df.iloc[:, col_idx]
            if not _is_date_column(col, series):
                continue
            dates = _as_datetimes(series)
            present = dates.notna()
            if not present.any():
                continue
            col_name = str(col)

            if set(_name_tokens(col)) & NO_FUTURE_TOKENS:
                future = present & (dates > _now_like(dates))
                if future.any():
                    self.issues.append(
                        ValidationIssue(
                            issue_type="date_logic",
                            column=col_name,
                            row_indices=series.index[future.to_numpy()].tolist(),
                            description=f"Found {int(future.sum())} future dates in '{col_name}' (may be invalid)",
                            severity="warning",
                            suggested_fix="Verify future dates are intentional",
                        )
                    )

            old = present & (dates.dt.year < 1900)
            if old.any():
                self.issues.append(
                    ValidationIssue(
                        issue_type="date_logic",
                        column=col_name,
                        row_indices=series.index[old.to_numpy()].tolist(),
                        description=f"Found {int(old.sum())} dates before 1900 in '{col_name}'",
                        severity="info",
                        suggested_fix="Verify historical dates are correct",
                    )
                )

    def _validate_cross_column_consistency(self, df: pd.DataFrame):
        """Flag rows where a start date is after its end date or min > max."""
        by_name = {normalize_header(c): c for c in df.columns}

        for start_name, end_name in self.date_pairs:
            start_col = by_name.get(normalize_header(start_name))
            end_col = by_name.get(normalize_header(end_name))
            if start_col is None or end_col is None:
                continue
            start = _select_series(df, start_col)
            end = _select_series(df, end_col)
            if not (
                _is_date_column(start_col, start) and _is_date_column(end_col, end)
            ):
                continue
            try:
                start_dates, end_dates = _as_datetimes(start), _as_datetimes(end)
                bad = (
                    start_dates.notna() & end_dates.notna() & (start_dates > end_dates)
                )
            except TypeError:  # one side timezone-aware, the other naive
                continue
            if bad.any():
                self.issues.append(
                    ValidationIssue(
                        issue_type="consistency",
                        column=f"{start_col} / {end_col}",
                        row_indices=df.index[bad.to_numpy()].tolist(),
                        description=f"Found {int(bad.sum())} rows where '{start_col}' > '{end_col}'",
                        severity="warning",
                        suggested_fix="Review date order - start should be before end",
                    )
                )

        for col in df.columns:
            tokens = _name_tokens(col)
            if "min" not in tokens:
                continue
            max_name = "_".join("max" if t == "min" else t for t in tokens)
            max_col = by_name.get(max_name)
            if max_col is None:
                continue
            low = pd.to_numeric(_select_series(df, col), errors="coerce").astype(float)
            high = pd.to_numeric(_select_series(df, max_col), errors="coerce").astype(
                float
            )
            bad = low.notna() & high.notna() & (low > high)
            if bad.any():
                self.issues.append(
                    ValidationIssue(
                        issue_type="consistency",
                        column=f"{col} / {max_col}",
                        row_indices=df.index[bad.to_numpy()].tolist(),
                        description=f"Found {int(bad.sum())} rows where min > max",
                        severity="warning",
                        suggested_fix="Review min/max values - min should be ≤ max",
                    )
                )

    def _validate_categorical_consistency(self, df: pd.DataFrame):
        """Report case-only variants such as Male / male / MALE (informational)."""
        for col_idx, col in enumerate(df.columns):
            series = df.iloc[:, col_idx]
            if infer_column_type(series) != "categorical":
                continue
            variants: Dict[str, List[str]] = {}
            for value in series.dropna().astype(str).unique():
                variants.setdefault(value.lower().strip(), []).append(value)
            examples = [group for group in variants.values() if len(group) > 1]
            if examples:
                self.issues.append(
                    ValidationIssue(
                        issue_type="consistency",
                        column=str(col),
                        row_indices=[],
                        description=f"Found case variations in '{col}': {examples[:3]}",
                        severity="info",
                        suggested_fix="Consider standardizing case (normalize_case)",
                    )
                )

    def _detect_format_issues(self, df: pd.DataFrame):
        """Report columns mixing grouped (1,234) and plain (1234) numbers."""
        for col_idx, col in enumerate(df.columns):
            series = df.iloc[:, col_idx]
            if not pd.api.types.is_object_dtype(series.dtype):
                continue
            text = series.dropna().astype(str)
            if len(text) < 10:
                continue
            grouped = text.str.contains(
                r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$", regex=True
            ).any()
            plain = text.str.contains(r"^\d{4,}$", regex=True).any()
            if grouped and plain:
                self.issues.append(
                    ValidationIssue(
                        issue_type="format",
                        column=str(col),
                        row_indices=[],
                        description=f"Mixed number formats in '{col}' (some with commas, some without)",
                        severity="info",
                        suggested_fix="Standardize number formatting",
                    )
                )


# ============================================================================
# PIPELINE SAFETY VALIDATOR
# ============================================================================
@dataclass
class PipelineViolation:
    """A single safety violation detected during pipeline execution."""

    check: str  # Name of the safety check
    severity: str  # 'warning' | 'error'
    message: str
    details: Optional[Dict[str, Any]] = None


@dataclass
class PipelineSafetyResult:
    """Result of all pipeline safety checks."""

    passed: bool
    violations: List[PipelineViolation]
    checks_run: List[str]


class DatasetValidator:
    """
    Pipeline safety validator.
    Ensures that cleaning operations do not cause destructive
    or unexpected changes to the dataset structure.

    Philosophy:
        - Row drops are only allowed when explicitly declared
        - Null creation above a threshold is a red flag
        - Column count must remain stable unless configured otherwise
        - Output schema must match an expected schema if provided
    """

    def __init__(
        self,
        allow_row_drops: bool = True,
        max_null_increase_pct: float = 5.0,
        allow_column_drops: bool = True,
    ):
        self.allow_row_drops = allow_row_drops
        self.max_null_increase_pct = max_null_increase_pct
        self.allow_column_drops = allow_column_drops
        self.logger = get_logger()

    def check_row_preservation(
        self,
        df_before: pd.DataFrame,
        df_after: pd.DataFrame,
        expected_drops: int = 0,
    ) -> Optional[PipelineViolation]:
        """
        Verify that the row count only changed by the expected amount.
        Returns a violation if more rows were dropped than expected.
        """
        dropped = len(df_before) - len(df_after)
        if dropped < 0:
            return PipelineViolation(
                check="row_preservation",
                severity="error",
                message=f"Row count INCREASED by {abs(dropped)} after cleaning ({len(df_before)} -> {len(df_after)})",
                details={
                    "before": len(df_before),
                    "after": len(df_after),
                    "delta": dropped,
                },
            )
        if not self.allow_row_drops and dropped > 0:
            return PipelineViolation(
                check="row_preservation",
                severity="error",
                message=f"Row drops are not allowed but {dropped} rows were removed.",
                details={
                    "before": len(df_before),
                    "after": len(df_after),
                    "dropped": dropped,
                },
            )
        if dropped > expected_drops:
            return PipelineViolation(
                check="row_preservation",
                severity="error",
                message=f"More rows dropped than expected: expected {expected_drops}, got {dropped}.",
                details={"expected_drops": expected_drops, "actual_drops": dropped},
            )
        return None

    def check_null_inflation(
        self,
        df_before: pd.DataFrame,
        df_after: pd.DataFrame,
    ) -> Optional[PipelineViolation]:
        """
        Ensure the cleaning process did not excessively create new nulls.
        """
        # Align columns
        common_cols = [c for c in df_before.columns if c in df_after.columns]
        before_nulls = df_before[common_cols].isna().sum().sum()
        after_nulls = df_after[common_cols].isna().sum().sum()
        total_cells = df_before[common_cols].size

        if total_cells == 0:
            return None

        new_nulls = max(0, int(after_nulls) - int(before_nulls))
        new_null_pct = (new_nulls / total_cells) * 100

        if new_null_pct > self.max_null_increase_pct:
            return PipelineViolation(
                check="null_inflation",
                severity="warning",
                message=(
                    f"Cleaning created {new_nulls} new nulls ({new_null_pct:.2f}% of cells), "
                    f"exceeding threshold of {self.max_null_increase_pct}%."
                ),
                details={
                    "nulls_before": int(before_nulls),
                    "nulls_after": int(after_nulls),
                    "new_nulls": new_nulls,
                    "new_null_pct": round(new_null_pct, 2),
                },
            )
        return None

    def check_column_preservation(
        self,
        df_before: pd.DataFrame,
        df_after: pd.DataFrame,
    ) -> Optional[PipelineViolation]:
        """Verify no unexpected column drops occurred."""
        dropped_cols = set(df_before.columns) - set(df_after.columns)
        added_cols = set(df_after.columns) - set(df_before.columns)

        if not self.allow_column_drops and dropped_cols:
            return PipelineViolation(
                check="column_preservation",
                severity="error",
                message=f"Column drops not allowed but {len(dropped_cols)} columns removed: {list(dropped_cols)}",
                details={"dropped": list(dropped_cols)},
            )
        if added_cols:
            # Just a warning — added columns are generally OK (e.g., flag columns)
            return PipelineViolation(
                check="column_preservation",
                severity="warning",
                message=f"{len(added_cols)} unexpected new columns added: {list(added_cols)}",
                details={"added": list(added_cols)},
            )
        return None

    def validate_output_schema(
        self,
        df: pd.DataFrame,
        expected_columns: List[str],
    ) -> Optional[PipelineViolation]:
        """Check that the output schema matches the expected column list."""
        missing = [c for c in expected_columns if c not in df.columns]
        extra = [c for c in df.columns if c not in expected_columns]

        if missing:
            return PipelineViolation(
                check="output_schema",
                severity="error",
                message=f"Output schema missing {len(missing)} expected columns: {missing}",
                details={"missing_columns": missing, "extra_columns": extra},
            )
        return None

    def run_pipeline_checks(
        self,
        df_before: pd.DataFrame,
        df_after: pd.DataFrame,
        expected_drops: int = 0,
        expected_columns: Optional[List[str]] = None,
    ) -> PipelineSafetyResult:
        """
        Run all safety checks in one call.

        Args:
            df_before: DataFrame before cleaning
            df_after: DataFrame after cleaning
            expected_drops: How many row drops were intentional
            expected_columns: Expected output column list (optional)

        Returns:
            PipelineSafetyResult
        """
        violations: List[PipelineViolation] = []
        checks_run = []

        v = self.check_row_preservation(df_before, df_after, expected_drops)
        checks_run.append("row_preservation")
        if v:
            violations.append(v)

        v = self.check_null_inflation(df_before, df_after)
        checks_run.append("null_inflation")
        if v:
            violations.append(v)

        v = self.check_column_preservation(df_before, df_after)
        checks_run.append("column_preservation")
        if v:
            violations.append(v)

        if expected_columns:
            v = self.validate_output_schema(df_after, expected_columns)
            checks_run.append("output_schema")
            if v:
                violations.append(v)

        errors = [v for v in violations if v.severity == "error"]
        result = PipelineSafetyResult(
            passed=len(errors) == 0,
            violations=violations,
            checks_run=checks_run,
        )

        if result.passed:
            self.logger.info("[green]Pipeline safety checks PASSED[/]")
        else:
            for vio in violations:
                self.logger.warning(
                    f"  [{vio.severity.upper()}] {vio.check}: {vio.message}"
                )

        return result
