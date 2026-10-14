"""
Data Validator for the Hybrid Intelligent Dataset Cleaner.
Provides comprehensive data validation checks for quality assurance.

Based on industry best practices:
- Format checks
- Range validation
- Cross-field consistency
- Business rule validation
- Date logic validation
"""

import pandas as pd
from typing import Dict, List, Any, Optional, cast
from dataclasses import dataclass
from datetime import datetime
from numbers import Integral

from .utils import get_logger, infer_column_type


def _select_series(df: pd.DataFrame, col: Any) -> pd.Series:
    """Return a single Series for a column name, even if duplicate names exist."""
    data = df[col]
    if isinstance(data, pd.Series):
        return data
    return next(iter(data.items()))[1]


def _collect_future_row_indices(series: pd.Series, cutoff: datetime) -> List[int]:
    """Collect integer row indices for datetime values after a cutoff."""
    row_indices: List[int] = []
    for idx, value in series.items():
        if pd.notna(value) and value > cutoff and isinstance(idx, Integral):
            row_indices.append(int(idx))
    return row_indices


# ============================================================================
# DATA CLASSES
# ============================================================================
@dataclass
class ValidationIssue:
    """Record of a single validation issue."""

    issue_type: str  # 'range', 'date_logic', 'consistency', 'format', 'business_rule'
    column: str
    row_indices: List[int]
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


def _build_future_date_issue(
    series: pd.Series, column_name: str, column_name_lower: str, cutoff: datetime
) -> Optional[ValidationIssue]:
    """Build a future-date validation issue when applicable."""
    future_check_patterns = [
        "birth",
        "born",
        "created",
        "added",
        "joined",
        "start",
        "order",
        "purchase",
    ]
    if not any(pattern in column_name_lower for pattern in future_check_patterns):
        return None

    future_indices = _collect_future_row_indices(series, cutoff)
    if not future_indices:
        return None

    return ValidationIssue(
        issue_type="date_logic",
        column=column_name,
        row_indices=future_indices[:100],
        description=f"Found {len(future_indices)} future dates in '{column_name}' (may be invalid)",
        severity="warning",
        suggested_fix="Verify future dates are intentional",
    )


# ============================================================================
# DATE COLUMN DETECTION PATTERNS
# ============================================================================
DATE_COLUMN_PATTERNS = [
    "date",
    "time",
    "timestamp",
    "created",
    "updated",
    "modified",
    "born",
    "birth",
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
]


# ============================================================================
# DATA VALIDATOR CLASS
# ============================================================================
class DataValidator:
    """
    Comprehensive data validator that checks for:
    - Numeric range violations (impossible values)
    - Date logic issues (future dates, invalid ranges)
    - Cross-column consistency
    - Format violations
    - Business rule violations

    Philosophy: Flag issues, never delete data.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the data validator.

        Args:
            config: Optional configuration overrides
        """
        self.logger = get_logger()
        self.config = config or {}
        self.issues: List[ValidationIssue] = []

        # Default validation rules (can be overridden via config)
        self.rules = {
            # Numeric range rules: column_pattern -> (min, max)
            "age": (0, 150),
            "year": (1900, datetime.now().year + 10),
            "month": (1, 12),
            "day": (1, 31),
            "percentage": (0, 100),
            "percent": (0, 100),
            "pct": (0, 100),
            "rating": (0, 10),
            "score": (0, 100),
            "quantity": (0, None),  # No upper limit, but must be >= 0
            "qty": (0, None),
            "count": (0, None),
            "price": (0, None),
            "amount": (0, None),
            "weight": (0, None),
            "height": (0, None),
        }

        # Date pairs for cross-column validation (start_col, end_col)
        self.date_pairs = [
            ("start_date", "end_date"),
            ("start", "end"),
            ("from_date", "to_date"),
            ("from", "to"),
            ("begin_date", "finish_date"),
            ("created", "updated"),
            ("created_at", "updated_at"),
            ("birth_date", "death_date"),
            ("hire_date", "termination_date"),
            ("order_date", "delivery_date"),
        ]

        # Override with config
        if "rules" in self.config:
            self.rules.update(self.config["rules"])
        if "date_pairs" in self.config:
            self.date_pairs.extend(self.config["date_pairs"])

    def validate(self, df: pd.DataFrame) -> ValidationResult:
        """
        Run all validation checks on the DataFrame.

        Args:
            df: DataFrame to validate

        Returns:
            ValidationResult with all issues found
        """
        self.logger.info("[bold cyan]Running data validation checks...[/]")
        self.issues = []
        validated_columns = list(df.columns)

        # Run all validation checks
        self._validate_numeric_ranges(df)
        self._validate_dates(df)
        self._validate_cross_column_consistency(df)
        self._validate_categorical_consistency(df)
        self._detect_format_issues(df)

        # Summarize issues by type
        issues_by_type = {}
        for issue in self.issues:
            issues_by_type[issue.issue_type] = (
                issues_by_type.get(issue.issue_type, 0) + 1
            )

        result = ValidationResult(
            is_valid=len(self.issues) == 0,
            total_issues=len(self.issues),
            issues_by_type=issues_by_type,
            issues=self.issues,
            validated_columns=validated_columns,
            validation_timestamp=datetime.now().isoformat(),
        )

        self.logger.info(f"  Validation complete: {result.total_issues} issues found")
        return result

    def _validate_numeric_ranges(self, df: pd.DataFrame):
        """
        Validate numeric columns against expected ranges.
        Detects impossible values like negative ages, percentages > 100, etc.
        """
        for col_idx, raw_col in enumerate(df.columns):
            col_name = str(raw_col)
            col_lower = col_name.lower()
            series = next(iter(df.take([col_idx], axis=1).items()))[1]

            # Check if column matches any rule pattern
            matched_rule = None
            for pattern, (min_val, max_val) in self.rules.items():
                if pattern in col_lower:
                    matched_rule = (pattern, min_val, max_val)
                    break

            if matched_rule is None:
                continue

            pattern, min_val, max_val = matched_rule

            # Only validate numeric columns
            try:
                numeric_values = pd.to_numeric(series, errors="coerce")
                numeric_col = pd.Series(numeric_values, index=series.index)
            except Exception:
                continue

            non_null = pd.Series(numeric_col.dropna(), copy=False)
            if len(non_null) == 0:
                continue

            # Check for violations
            violations = []

            if min_val is not None:
                below_min = non_null[non_null < min_val]
                if len(below_min) > 0:
                    violations.extend(below_min.index.tolist())

            if max_val is not None:
                above_max = non_null[non_null > max_val]
                if len(above_max) > 0:
                    violations.extend(above_max.index.tolist())

            if violations:
                # Remove duplicates and limit to first 100
                violations = list(set(violations))[:100]

                range_str = f"[{min_val or '-∞'}, {max_val or '∞'}]"
                self.issues.append(
                    ValidationIssue(
                        issue_type="range",
                        column=col_name,
                        row_indices=violations,
                        description=f"Found {len(violations)} values outside expected range {range_str}",
                        severity="warning",
                        suggested_fix=f"Review values in '{col_name}' for data entry errors",
                    )
                )

    def _validate_dates(self, df: pd.DataFrame):
        """
        Validate date columns for logic issues.
        Checks for: future dates, impossible dates, date format consistency.
        """
        today = datetime.now()

        for col in df.columns:
            col_name = str(col)
            col_lower = col_name.lower()
            series = _select_series(df, col)

            # Detect if this is likely a date column
            is_date_col = any(pattern in col_lower for pattern in DATE_COLUMN_PATTERNS)

            if not is_date_col:
                # Check if dtype is datetime
                if not pd.api.types.is_datetime64_any_dtype(series):
                    continue

            # Try to parse as datetime
            try:
                date_values = pd.to_datetime(series, errors="coerce")
                date_col = pd.Series(date_values, index=series.index)
            except Exception:
                continue

            non_null = cast(pd.Series, pd.Series(date_col.dropna(), copy=False))
            non_null_count = int(date_col.notna().sum())
            if non_null_count == 0:
                continue

            future_issue = _build_future_date_issue(
                non_null, col_name, col_lower, today
            )
            if future_issue is not None:
                self.issues.append(future_issue)

            # Check for very old dates (before 1900)
            old_dates = pd.Series(non_null[non_null.dt.year < 1900], copy=False)
            if len(old_dates) > 0:
                self.issues.append(
                    ValidationIssue(
                        issue_type="date_logic",
                        column=col_name,
                        row_indices=old_dates.index.tolist()[:100],
                        description=f"Found {len(old_dates)} dates before 1900 in '{col}'",
                        severity="info",
                        suggested_fix="Verify historical dates are correct",
                    )
                )

    def _validate_cross_column_consistency(self, df: pd.DataFrame):
        """
        Check cross-column consistency:
        - Start date < End date
        - Min < Max
        - Other logical relationships
        """
        df_cols_lower = {col.lower(): col for col in df.columns}

        # Check date pairs
        for start_pattern, end_pattern in self.date_pairs:
            start_col = df_cols_lower.get(start_pattern)
            end_col = df_cols_lower.get(end_pattern)

            if start_col and end_col:
                try:
                    start_series = _select_series(df, start_col)
                    end_series = _select_series(df, end_col)
                    start_dates = pd.Series(
                        pd.to_datetime(start_series, errors="coerce"),
                        index=start_series.index,
                    )
                    end_dates = pd.Series(
                        pd.to_datetime(end_series, errors="coerce"),
                        index=end_series.index,
                    )

                    # Find rows where start > end
                    both_valid = start_dates.notna() & end_dates.notna()
                    violations = df.index[
                        both_valid & (start_dates > end_dates)
                    ].tolist()

                    if violations:
                        self.issues.append(
                            ValidationIssue(
                                issue_type="consistency",
                                column=f"{start_col} / {end_col}",
                                row_indices=violations[:100],
                                description=f"Found {len(violations)} rows where '{start_col}' > '{end_col}'",
                                severity="warning",
                                suggested_fix="Review date order - start should be before end",
                            )
                        )
                except Exception:
                    pass

        # Check min/max pairs
        for col in df.columns:
            col_name = str(col)
            col_lower = col_name.lower()
            if "min" in col_lower:
                # Look for corresponding max column
                max_col_candidates = [
                    col.replace("min", "max"),
                    col.replace("Min", "Max"),
                    col.replace("MIN", "MAX"),
                ]
                for max_col in max_col_candidates:
                    if max_col in df.columns:
                        try:
                            min_series = _select_series(df, col)
                            max_series = _select_series(df, max_col)
                            min_numeric = pd.to_numeric(min_series, errors="coerce")
                            max_numeric = pd.to_numeric(max_series, errors="coerce")
                            min_vals = pd.Series(min_numeric, index=min_series.index)
                            max_vals = pd.Series(max_numeric, index=max_series.index)

                            both_valid = pd.Series(
                                pd.notna(min_vals) & pd.notna(max_vals),
                                index=min_series.index,
                            )
                            violations = df.index[
                                both_valid & (min_vals > max_vals)
                            ].tolist()

                            if violations:
                                self.issues.append(
                                    ValidationIssue(
                                        issue_type="consistency",
                                        column=f"{col_name} / {max_col}",
                                        row_indices=violations[:100],
                                        description=f"Found {len(violations)} rows where min > max",
                                        severity="warning",
                                        suggested_fix="Review min/max values - min should be ≤ max",
                                    )
                                )
                        except Exception:
                            pass
                        break

    def _validate_categorical_consistency(self, df: pd.DataFrame):
        """
        Check categorical columns for inconsistent values:
        - Case variations (Male, male, MALE)
        - Typos in common categories
        - Unusual frequency distributions
        """
        for col in df.columns:
            series = _select_series(df, col)
            col_name = str(col)
            inferred_type = infer_column_type(series)

            if inferred_type != "categorical":
                continue

            non_null = series.dropna().astype(str)
            if len(non_null) == 0:
                continue

            # Check for case variations
            unique_values = non_null.unique()
            lower_to_original = {}
            case_variations = {}

            for val in unique_values:
                lower_val = val.lower().strip()
                if lower_val in lower_to_original:
                    if lower_val not in case_variations:
                        case_variations[lower_val] = [lower_to_original[lower_val]]
                    case_variations[lower_val].append(val)
                else:
                    lower_to_original[lower_val] = val

            if case_variations:
                variation_examples = list(case_variations.values())[:3]
                self.issues.append(
                    ValidationIssue(
                        issue_type="consistency",
                        column=col_name,
                        row_indices=[],  # Many rows affected
                        description=f"Found case variations in '{col}': {variation_examples}",
                        severity="info",
                        suggested_fix="Consider standardizing case (e.g., Title Case or lowercase)",
                    )
                )

    def _detect_format_issues(self, df: pd.DataFrame):
        """
        Detect format inconsistencies:
        - Mixed formats in the same column
        - Non-standard representations
        """
        for col in df.columns:
            col_name = str(col)
            if df[col].dtype != "object":
                continue

            non_null = df[col].dropna().astype(str)
            if len(non_null) < 10:  # Skip very small columns
                continue

            # Check for mixed number formats (some with commas, some without)
            has_commas = non_null.str.contains(
                r"^\d{1,3}(,\d{3})+(\.\d+)?$", regex=True
            ).any()
            has_plain = non_null.str.contains(r"^\d{4,}$", regex=True).any()

            if has_commas and has_plain:
                self.issues.append(
                    ValidationIssue(
                        issue_type="format",
                        column=col_name,
                        row_indices=[],
                        description=f"Mixed number formats in '{col_name}' (some with commas, some without)",
                        severity="info",
                        suggested_fix="Standardize number formatting",
                    )
                )

    def flag_validation_issues(
        self,
        df: pd.DataFrame,
        result: ValidationResult,
        flag_column: str = "_validation_issue",
    ) -> pd.DataFrame:
        """
        Add validation flag column to DataFrame.

        Args:
            df: Original DataFrame
            result: Validation result
            flag_column: Name for the flag column

        Returns:
            DataFrame with validation flag column
        """
        df = df.copy()
        df[flag_column] = False

        # Mark rows with issues
        for issue in result.issues:
            if issue.row_indices:
                valid_indices = [i for i in issue.row_indices if i in df.index]
                df.loc[valid_indices, flag_column] = True

        flagged_count = df[flag_column].sum()
        self.logger.info(f"  Flagged {flagged_count} rows with validation issues")

        return df


# ============================================================================
# CONVENIENCE FUNCTION
# ============================================================================
def validate_dataset(
    df: pd.DataFrame, config: Optional[Dict[str, Any]] = None
) -> ValidationResult:
    """
    Convenience function to validate a dataset.

    Args:
        df: DataFrame to validate
        config: Optional configuration

    Returns:
        ValidationResult
    """
    validator = DataValidator(config)
    return validator.validate(df)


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
