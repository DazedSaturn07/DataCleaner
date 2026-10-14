"""
Data Profiler for the Hybrid Intelligent Dataset Cleaner.
Provides comprehensive dataset analysis and quality metrics.
"""

import re
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
from dataclasses import dataclass, field
from datetime import datetime

from .utils import get_logger, get_column_profile, validate_dataframe
from .type_classifier import classify_majority_type


def _is_text_like(series: pd.Series) -> bool:
    """True for classic object columns and pandas string-backed columns."""
    return pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(
        series.dtype
    )


# ============================================================================
# DATA CLASSES
# ============================================================================
@dataclass
class ColumnProfile:
    """Detailed profile for a single column."""

    name: str
    dtype: str
    inferred_type: str
    total_count: int
    missing_count: int
    missing_pct: float
    unique_count: int
    unique_pct: float
    quality_score: float = 100.0
    is_near_constant: bool = False  # >95% same value
    mode_value: Optional[Any] = None  # Most frequent value
    mode_frequency: int = 0  # Count of mode value
    is_id_like: bool = False
    is_pii_like: bool = False
    has_currency: bool = False
    has_percentage: bool = False
    has_mixed_types: bool = False
    whitespace_count: int = 0  # Cells with leading/trailing whitespace
    invalid_examples: List[Any] = field(
        default_factory=list
    )  # Sample invalid/suspicious values
    outlier_count: int = 0  # Number of IQR outliers detected
    target_type: str = "unknown"
    type_confidence: float = 0.0
    valid_count: int = 0
    invalid_count: int = 0
    convertible_count: int = 0
    unconvertible_count: int = 0
    is_delimiter_packed: bool = False
    suggested_delimiter: Optional[str] = None
    issues: List[str] = field(default_factory=list)
    statistics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetProfile:
    """Comprehensive profile for an entire dataset."""

    filename: str
    timestamp: str
    rows: int
    columns: int
    memory_mb: float
    total_missing_pct: float
    duplicate_rows: int
    column_profiles: List[ColumnProfile]
    overall_quality_score: float
    quality_score_breakdown: Dict[str, float]
    data_types_summary: Dict[str, int]
    issues_summary: List[str]
    near_constant_columns: List[str] = field(
        default_factory=list
    )  # Columns with >95% same value
    constant_columns: List[str] = field(
        default_factory=list
    )  # Columns with 100% same value


# ============================================================================
# DATA PROFILER CLASS
# ============================================================================
class DataProfiler:
    """
    Comprehensive data profiler that analyzes datasets and generates
    quality metrics without modifying the data.
    """

    def __init__(self):
        self.logger = get_logger()

    def profile(self, df: pd.DataFrame, filename: str = "dataset") -> DatasetProfile:
        """
        Generate a comprehensive profile for a dataset.

        Args:
            df: DataFrame to profile
            filename: Name of the source file

        Returns:
            DatasetProfile with all metrics
        """
        self.logger.info(f"[bold green]Profiling dataset:[/] {filename}")

        # Basic validation
        validation = validate_dataframe(df)

        # Profile each column
        column_profiles = []
        type_counts = {}
        all_issues = []
        near_constant_cols = []
        constant_cols = []

        for col_idx, col in enumerate(df.columns):
            col_profile = self._profile_column(df.iloc[:, col_idx])
            column_profiles.append(col_profile)

            # Count types
            inferred_type = col_profile.inferred_type
            type_counts[inferred_type] = type_counts.get(inferred_type, 0) + 1

            # Track near-constant and constant columns
            if col_profile.unique_count == 1:
                constant_cols.append(col)
            elif col_profile.is_near_constant:
                near_constant_cols.append(col)

            # Collect issues
            all_issues.extend([f"[{col}] {issue}" for issue in col_profile.issues])

        # Calculate overall quality score with new formula
        if column_profiles:
            quality_score, score_breakdown = self._calculate_dataset_quality_score(
                validation, column_profiles, all_issues
            )
            overall_quality = quality_score
        else:
            overall_quality = 0.0
            score_breakdown = {}

        # Add dataset-level issues
        if validation["duplicate_pct"] > 0:
            all_issues.append(
                f"Dataset has {validation['duplicate_rows']} duplicate rows ({validation['duplicate_pct']}%)"
            )

        if validation["missing_pct"] > 20:
            all_issues.append(
                f"High overall missing rate: {validation['missing_pct']}%"
            )

        profile = DatasetProfile(
            filename=filename,
            timestamp=datetime.now().isoformat(),
            rows=validation["rows"],
            columns=validation["columns"],
            memory_mb=validation["memory_mb"],
            total_missing_pct=validation["missing_pct"],
            duplicate_rows=validation["duplicate_rows"],
            column_profiles=column_profiles,
            overall_quality_score=round(overall_quality, 2),
            quality_score_breakdown=score_breakdown,
            data_types_summary=type_counts,
            issues_summary=all_issues,
            near_constant_columns=near_constant_cols,
            constant_columns=constant_cols,
        )

        self._log_profile_summary(profile)
        return profile

    def _profile_column(self, series: pd.Series) -> ColumnProfile:
        """
        Generate a detailed profile for a single column.

        Args:
            series: Column to profile

        Returns:
            ColumnProfile with metrics and issues
        """
        # Get basic stats
        stats = get_column_profile(series)

        # Calculate mode (most frequent value)
        non_null = series.dropna()
        mode_value = None
        mode_frequency = 0
        is_near_constant = False

        if len(non_null) > 0:
            value_counts = non_null.value_counts()
            if len(value_counts) > 0:
                mode_value = value_counts.index[0]
                mode_frequency = int(value_counts.iloc[0])
                # Near-constant: >95% same value
                mode_pct = mode_frequency / len(non_null)
                is_near_constant = mode_pct > 0.95 and stats["unique_count"] > 1

        # Advanced detection (ID, PII, Currency, Percentage, Mixed Types)
        is_id_like = False
        is_pii_like = False
        has_currency = False
        has_percentage = False
        has_mixed_types = False

        name_lower = stats["name"].lower()
        if (
            any(
                x in name_lower
                for x in ["id", "uuid", "guid", "pk", "key", "code", "sku"]
            )
            and stats["unique_pct"] > 90
        ):
            is_id_like = True

        if any(
            x in name_lower
            for x in [
                "email",
                "phone",
                "ssn",
                "social",
                "address",
                "name",
                "credit",
                "card",
            ]
        ):
            is_pii_like = True

        if _is_text_like(series):
            sample = non_null.astype(str).head(100)
            if sample.str.contains(
                r"^[\$€£¥₹₽₩฿]\s*|\s*[\$€£¥₹₽₩฿]$", regex=True
            ).any():
                has_currency = True
            if sample.str.contains(r"^\s*[\d,\.]+\s*%$", regex=True).any():
                has_percentage = True

            # Simple mixed type detection (e.g., numbers mixed with regular text)
            num_matches = sample.str.match(r"^-?\d*\.?\d+$").sum()
            if 0 < num_matches < len(sample):
                has_mixed_types = True

        # Detect issues
        issues = self._detect_column_issues(series, stats, is_id_like, has_mixed_types)

        # Count whitespace cells
        whitespace_count = 0
        invalid_examples: List[Any] = []
        outlier_count = 0
        if _is_text_like(series):
            non_null_str = series.dropna().astype(str)
            ws_mask = non_null_str != non_null_str.str.strip()
            whitespace_count = int(ws_mask.sum())
            # Collect a few invalid / suspicious values (empty, weird chars, known null markers)
            null_markers = {
                "na",
                "n/a",
                "none",
                "null",
                "nil",
                "-",
                "--",
                "?",
                "unknown",
                "nan",
            }
            bad_mask = non_null_str.str.lower().str.strip().isin(null_markers) | (
                non_null_str.str.strip() == ""
            )
            invalid_examples = non_null_str[bad_mask].head(5).tolist()

        if stats["inferred_type"] == "numeric" and "q1" in stats and "q3" in stats:
            try:
                numeric = pd.to_numeric(series, errors="coerce").dropna()
                q1, q3 = stats["q1"], stats["q3"]
                iqr = q3 - q1
                outlier_mask = (numeric < q1 - 1.5 * iqr) | (numeric > q3 + 1.5 * iqr)
                outlier_count = int(outlier_mask.sum())
            except Exception:
                outlier_count = 0

        # Calculate quality score (0-100)
        quality_score = self._calculate_column_quality_score(stats, issues)

        # Detect delimiter-packed rows
        is_delimiter_packed = False
        suggested_delimiter = None
        if _is_text_like(series):
            delimiters = [",", ";", "|", "\t"]
            sample = non_null.astype(str).head(100)
            if len(sample) > 0:
                for d in delimiters:
                    counts = sample.str.count(re.escape(d))
                    if counts.mean() > 1.0 and counts.std() < 0.5:
                        is_delimiter_packed = True
                        suggested_delimiter = d
                        break

        # Target type classification
        type_info = classify_majority_type(series)

        return ColumnProfile(
            name=stats["name"],
            dtype=stats["dtype"],
            inferred_type=stats["inferred_type"],
            total_count=stats["total_count"],
            missing_count=stats["missing_count"],
            missing_pct=stats["missing_pct"],
            unique_count=stats["unique_count"],
            unique_pct=stats["unique_pct"],
            quality_score=quality_score,
            is_near_constant=is_near_constant,
            mode_value=mode_value,
            mode_frequency=mode_frequency,
            is_id_like=is_id_like,
            is_pii_like=is_pii_like,
            has_currency=has_currency,
            has_percentage=has_percentage,
            has_mixed_types=has_mixed_types,
            whitespace_count=whitespace_count,
            invalid_examples=invalid_examples,
            outlier_count=outlier_count,
            target_type=type_info["target_type"],
            type_confidence=type_info["confidence"],
            valid_count=type_info["valid_count"],
            invalid_count=type_info["invalid_count"],
            convertible_count=type_info["convertible_count"],
            unconvertible_count=type_info["unconvertible_count"],
            is_delimiter_packed=is_delimiter_packed,
            suggested_delimiter=suggested_delimiter,
            issues=issues,
            statistics={
                k: v
                for k, v in stats.items()
                if k
                not in [
                    "name",
                    "dtype",
                    "inferred_type",
                    "total_count",
                    "missing_count",
                    "missing_pct",
                    "unique_count",
                    "unique_pct",
                ]
            },
        )

    def _detect_column_issues(
        self,
        series: pd.Series,
        stats: Dict[str, Any],
        is_id_like: bool = False,
        has_mixed_types: bool = False,
    ) -> List[str]:
        """
        Detect potential issues in a column.

        Args:
            series: Column to analyze
            stats: Pre-computed statistics

        Returns:
            List of issue descriptions
        """
        issues = []

        # Missing values
        if stats["missing_pct"] > 0:
            if stats["missing_pct"] > 50:
                issues.append(f"High missing rate: {stats['missing_pct']}%")
            elif stats["missing_pct"] > 20:
                issues.append(f"Moderate missing rate: {stats['missing_pct']}%")

        # Constant columns (only one unique value)
        if stats["unique_count"] == 1:
            issues.append("Constant column (single value)")

        # High cardinality for categorical
        if stats["inferred_type"] == "categorical":
            if stats["unique_pct"] > 50:
                issues.append("High cardinality categorical - may need review")

        # Numeric outliers
        if stats["inferred_type"] == "numeric" and "std" in stats:
            if stats["std"] > 0:
                # Check for extreme values using IQR
                q1 = stats.get("q1", 0)
                q3 = stats.get("q3", 0)
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr

                non_null = pd.Series(
                    pd.to_numeric(series.dropna(), errors="coerce")
                ).dropna()
                outliers = ((non_null < lower_bound) | (non_null > upper_bound)).sum()

                if outliers > 0:
                    outlier_pct = round(outliers / len(non_null) * 100, 2)
                    if outlier_pct > 5:
                        issues.append(
                            f"Contains {outliers} potential outliers ({outlier_pct}%)"
                        )

        # Check for whitespace issues
        if _is_text_like(series):
            non_null = series.dropna()
            if len(non_null) > 0:
                sample = non_null.astype(str)
                has_leading_space = (sample != sample.str.lstrip()).any()
                has_trailing_space = (sample != sample.str.rstrip()).any()

                if has_leading_space or has_trailing_space:
                    issues.append("Contains leading/trailing whitespace")

        # Empty strings
        if _is_text_like(series):
            empty_strings = (series.astype(str).str.strip() == "").sum()
            if empty_strings > 0:
                issues.append(f"Contains {empty_strings} empty strings")

        # Mixed types
        if has_mixed_types:
            issues.append("Column contains mixed data types")

        return issues

    def _calculate_column_quality_score(
        self, stats: Dict[str, Any], issues: List[str]
    ) -> float:
        """
        Calculate a quality score for a column (0-100).

        Args:
            stats: Column statistics
            issues: Detected issues

        Returns:
            Quality score
        """
        score = 100.0

        # Deduct for missing values (up to -30)
        missing_penalty = min(stats["missing_pct"] * 0.6, 30)
        score -= missing_penalty

        # Deduct for each issue (up to -5 each)
        issue_penalty = min(len(issues) * 5, 20)
        score -= issue_penalty

        # Bonus for zero missing (+5)
        if stats["missing_pct"] == 0:
            score = min(score + 5, 100)

        return max(round(score, 2), 0)

    def _calculate_dataset_quality_score(
        self,
        validation: Dict[str, Any],
        column_profiles: List[ColumnProfile],
        all_issues: List[str],
    ) -> Tuple[float, Dict[str, float]]:
        """
        Calculate the dataset overall quality score based on the 100-point formula.
        """
        missing_cells = sum(cp.missing_count for cp in column_profiles)
        total_cells = validation.get("total_cells", 1)
        missing_pct = missing_cells / total_cells if total_cells > 0 else 0

        # 1. Missing Values (20 pts)
        missing_score = max(0, 20 - (missing_pct * 100))

        # 2. Duplicates (15 pts)
        duplicate_pct = validation.get("duplicate_pct", 0)
        duplicate_score = max(0, 15 - (duplicate_pct * 1.5))

        # 3. Type Consistency (15 pts)
        mixed_types_cols = sum(1 for cp in column_profiles if cp.has_mixed_types)
        type_consistency_score = max(0, 15 - (mixed_types_cols * 3))

        # 4. Format Consistency (15 pts)
        format_issues = sum(
            1
            for issue in all_issues
            if "whitespace" in issue.lower() or "empty strings" in issue.lower()
        )
        format_consistency_score = max(0, 15 - (format_issues * 0.5))

        # 5. Outliers (10 pts)
        outlier_issues = sum(1 for issue in all_issues if "outlier" in issue.lower())
        outliers_score = max(0, 10 - (outlier_issues * 2))

        # 6. Schema Validity (10 pts)
        schema_validity_score = 10.0  # Baseline

        # 7. PII Risk (5 pts)
        pii_cols = sum(1 for cp in column_profiles if cp.is_pii_like)
        pii_risk_score = max(0, 5 - (pii_cols * 1))

        # 8. Column Health (10 pts)
        low_health_cols = sum(1 for cp in column_profiles if cp.quality_score < 70)
        column_health_score = max(0, 10 - (low_health_cols * 2))

        total_score = (
            missing_score
            + duplicate_score
            + type_consistency_score
            + format_consistency_score
            + outliers_score
            + schema_validity_score
            + pii_risk_score
            + column_health_score
        )

        breakdown = {
            "missing_values": round(missing_score, 2),
            "duplicates": round(duplicate_score, 2),
            "type_consistency": round(type_consistency_score, 2),
            "format_consistency": round(format_consistency_score, 2),
            "outliers": round(outliers_score, 2),
            "schema_validity": round(schema_validity_score, 2),
            "pii_risk": round(pii_risk_score, 2),
            "column_health": round(column_health_score, 2),
        }

        return round(total_score, 2), breakdown

    def _log_profile_summary(self, profile: DatasetProfile):
        """Log a summary of the profile."""
        self.logger.info(f"  Rows: {profile.rows:,}")
        self.logger.info(f"  Columns: {profile.columns}")
        self.logger.info(f"  Memory: {profile.memory_mb:.2f} MB")
        self.logger.info(f"  Missing: {profile.total_missing_pct}%")
        self.logger.info(f"  Duplicates: {profile.duplicate_rows}")
        self.logger.info(f"  Quality Score: {profile.overall_quality_score}/100")

        if profile.issues_summary:
            self.logger.warning(f"  Issues found: {len(profile.issues_summary)}")

    def get_cleaning_recommendations(
        self, profile: DatasetProfile
    ) -> Dict[str, List[str]]:
        """
        Generate cleaning recommendations based on profile.

        Args:
            profile: Dataset profile

        Returns:
            Dictionary of recommended actions by category
        """
        recommendations = {
            "formatting": [],
            "imputation": [],
            "removal": [],
            "review": [],
        }

        for col_profile in profile.column_profiles:
            col_name = col_profile.name

            for issue in col_profile.issues:
                if "whitespace" in issue.lower():
                    recommendations["formatting"].append(
                        f"Strip whitespace from '{col_name}'"
                    )

                if "missing" in issue.lower():
                    if col_profile.missing_pct > 80:
                        recommendations["review"].append(
                            f"Review column '{col_name}' - {col_profile.missing_pct}% missing"
                        )
                    else:
                        recommendations["imputation"].append(
                            f"Impute missing values in '{col_name}' ({col_profile.missing_pct}%)"
                        )

                if "constant" in issue.lower():
                    recommendations["review"].append(
                        f"Column '{col_name}' has only one value - consider removal"
                    )

                if "empty strings" in issue.lower():
                    recommendations["formatting"].append(
                        f"Replace empty strings with null in '{col_name}'"
                    )

        # Duplicate rows
        if profile.duplicate_rows > 0:
            recommendations["removal"].append(
                f"Remove {profile.duplicate_rows} duplicate rows"
            )

        return recommendations


def profile_dataset(df: pd.DataFrame, filename: str = "dataset") -> DatasetProfile:
    """
    Convenience function to profile a dataset.

    Args:
        df: DataFrame to profile
        filename: Source filename

    Returns:
        DatasetProfile object
    """
    profiler = DataProfiler()
    return profiler.profile(df, filename)
