"""
Rule Engine for the Hybrid Intelligent Dataset Cleaner.
Provides deterministic, rule-based cleaning operations.
"""

import re
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from datetime import datetime

from .utils import get_logger, infer_column_type
from .preprocessing_registry import get_operation_by_id
from .parsing import (
    is_identifier,
    parse_number,
    parse_date,
    normalize_header,
    unique_headers,
)
from .value_parsers import parse_english_number, parse_spoken_digits, repair_unicode
from .type_classifier import classify_majority_type
from .profiler import DataProfiler


def _series_at(df: pd.DataFrame, col_idx: int) -> pd.Series:
    """Return the Series at a column position, even when labels are duplicated."""
    return next(iter(df.take([col_idx], axis=1).items()))[1]


def _is_text_like(series: pd.Series) -> bool:
    """True for classic object columns and pandas string-backed columns."""
    return pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(
        series.dtype
    )


def _text_column_indices(df: pd.DataFrame) -> List[int]:
    """Column positions that should be treated as text-like."""
    return [idx for idx in range(len(df.columns)) if _is_text_like(_series_at(df, idx))]


def _normalize_text_dtypes_for_assignment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert pandas string-backed columns to object columns before in-place fixes.
    Pandas 3 rejects assigning booleans/numbers into string dtype columns.
    """
    if len(df.columns) == 0:
        return df.copy()

    columns = []
    for col_idx in range(len(df.columns)):
        series = _series_at(df, col_idx).copy()
        if pd.api.types.is_string_dtype(series.dtype):
            series = series.astype(object)
        columns.append(series)

    normalized = pd.concat(columns, axis=1)
    normalized.columns = df.columns
    return normalized


def _replace_column_at(
    df: pd.DataFrame, col_idx: int, values: pd.Series
) -> pd.DataFrame:
    """Return a copy of df with one positional column replaced, allowing dtype changes."""
    replacement = pd.Series(values, index=df.index, name=df.columns[col_idx])
    columns = []
    for idx in range(len(df.columns)):
        columns.append(replacement if idx == col_idx else _series_at(df, idx).copy())

    result = pd.concat(columns, axis=1)
    result.columns = df.columns
    return result


# ============================================================================
# DATA CLASSES
# ============================================================================
@dataclass
class CleaningAction:
    """
    Full audit log record for every cleaning action.
    Matches the canonical audit_log_schema.
    """

    operation_id: str = ""  # Registry operation id, e.g. 'trim_whitespace'
    operation_name: str = ""  # Human-readable name
    category: str = ""  # e.g. 'text_cleaning'
    column: Optional[str] = None  # Column affected (None for row-level ops)
    row_index: Optional[int] = None  # Row index if applicable
    old_value: Optional[Any] = None  # Sample original value
    new_value: Optional[Any] = None  # Sample cleaned value
    reason: str = ""  # Why the fix was applied
    confidence: float = 1.0  # 0.0–1.0 confidence in the fix
    severity: str = "low"  # 'low' | 'medium' | 'high' | 'critical'
    was_applied: bool = True  # Whether the fix was actually applied
    is_reversible: bool = False  # Whether the operation is reversible
    timestamp: str = ""  # ISO datetime
    rows_affected: int = 0  # Total rows affected
    description: str = ""  # Legacy / extended description
    # Back-compat aliases
    action_type: str = ""  # Legacy alias for operation_id
    before_sample: Optional[Any] = None  # Legacy alias for old_value
    after_sample: Optional[Any] = None  # Legacy alias for new_value

    def __post_init__(self):
        # Synchronize legacy and new fields
        if not self.operation_id and self.action_type:
            self.operation_id = self.action_type
        if not self.action_type and self.operation_id:
            self.action_type = self.operation_id

        if not self.operation_name and self.operation_id:
            self.operation_name = self.operation_id.replace("_", " ").title()
        if not self.category:
            self.category = "other"
        if not self.reason and self.description:
            self.reason = self.description
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()

        valid_severities = {"low", "medium", "high", "critical"}
        if self.severity not in valid_severities:
            self.severity = "low"
        self.confidence = float(max(0.0, min(1.0, self.confidence)))

        if self.old_value is None and self.before_sample is not None:
            self.old_value = self.before_sample
        if self.before_sample is None and self.old_value is not None:
            self.before_sample = self.old_value

        if self.new_value is None and self.after_sample is not None:
            self.new_value = self.after_sample
        if self.after_sample is None and self.new_value is not None:
            self.after_sample = self.new_value


@dataclass
class RuleEngineResult:
    """Result of rule engine cleaning."""

    cleaned_df: pd.DataFrame
    actions: List[CleaningAction]
    rows_before: int
    rows_after: int
    columns_before: int
    columns_after: int


# ============================================================================
# RULE ENGINE CLASS
# ============================================================================
class RuleEngine:
    """
    Deterministic rule-based cleaning engine.
    Applies safe, predictable transformations to data.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the rule engine.

        Args:
            config: Optional configuration overrides
        """
        self.logger = get_logger()
        self.config = config or {}
        self.actions: List[CleaningAction] = []

        # Default configuration
        self.strip_whitespace = self.config.get("strip_whitespace", True)
        self.remove_duplicates = self.config.get("remove_duplicates", False)
        self.normalize_case = self.config.get("normalize_case", False)
        self.fix_empty_strings = self.config.get("fix_empty_strings", True)
        self.standardize_dates = self.config.get("standardize_dates", True)
        self.remove_empty_rows = self.config.get("remove_empty_rows", True)
        self.remove_empty_cols = self.config.get("remove_empty_cols", True)
        self.duplicate_keep = self.config.get("duplicate_keep", "first")

    def clean(self, df: pd.DataFrame, profile=None) -> RuleEngineResult:
        """
        Apply all rule-based cleaning operations.
        Includes operations from Power BI, Excel, and Tableau.

        Args:
            df: DataFrame to clean
            profile: Optional pre-calculated dataset profile

        Returns:
            RuleEngineResult with cleaned data and actions
        """
        self.logger.info("[bold cyan]Rule Engine:[/] Starting rule-based cleaning")
        self.actions = []

        # Use profile if provided, or create a temporary one for detection
        if profile is None:
            temp_profiler = DataProfiler()
            profile = temp_profiler.profile(df, "internal_temp")

        rows_before = len(df)
        cols_before = len(df.columns)

        # Create a copy to avoid modifying original, and make text columns
        # writable across pandas object/string dtype versions.
        cleaned = _normalize_text_dtypes_for_assignment(df)

        # ============================================================
        # PHASE 1: STRUCTURAL CLEANING
        # ============================================================
        # Split delimiter-packed columns (Excel 'Text to Columns' equivalent)
        cleaned = self._split_delimiter_packed_columns(cleaned, profile)

        if self.remove_empty_rows:
            cleaned = self._remove_empty_rows(cleaned)

        if self.remove_empty_cols:
            cleaned = self._remove_empty_columns(cleaned)

        # ============================================================
        # PHASE 2: TEXT CLEANING (Excel/Power BI operations)
        # ============================================================
        if self.strip_whitespace:
            cleaned = self._strip_whitespace(cleaned)

        # Clean non-printable characters (Excel CLEAN function)
        if self.config.get("clean_non_printable", True):
            cleaned = self._clean_non_printable(cleaned)

        # Remove extra spaces (multiple spaces to single)
        if self.config.get("normalize_spaces", True):
            cleaned = self._normalize_spaces(cleaned)

        if self.fix_empty_strings:
            cleaned = self._fix_empty_strings(cleaned)

        # Repair Unicode (crash protection)
        if self.config.get("repair_unicode", True):
            cleaned = self._repair_unicode(cleaned)

        # Standardize null representations (NA, N/A, NULL, None, -, etc.)
        if self.config.get("standardize_nulls", True):
            cleaned = self._standardize_nulls(cleaned)

        # Re-run structural emptiness after null markers like "N/A" and ",,,,"
        # have been converted to real nulls.
        if self.remove_empty_rows and len(cleaned.columns) > 1:
            cleaned = self._remove_empty_rows(cleaned)

        if self.remove_empty_cols:
            cleaned = self._remove_empty_columns(cleaned)

        # ============================================================
        # PHASE 2.5: MAJORITY TYPE CLASSIFICATION & TARGETED FIXES
        # ============================================================
        if self.config.get("convert_word_numbers", False):
            cleaned = self._apply_majority_type_fixes(cleaned)

        # ============================================================
        # PHASE 3: VALUE STANDARDIZATION (Tableau Prep/Power BI)
        # ============================================================
        # Standardize case for categorical columns
        if self.normalize_case:
            cleaned = self._standardize_case(cleaned)

        # Standardize common country/category export noise.
        if self.config.get("category_aliases"):
            cleaned = self._standardize_common_categories(cleaned)

        # Clean currency and number formatting
        if self.config.get("strip_currency_symbols", False):
            cleaned = self._clean_currency_symbols(cleaned)

        # Clean percentage values
        cleaned = self._clean_percentages(cleaned)

        # Repair dirty numeric exports such as "$ 4o8,35,783",
        # "2.278.845", "178c", and "8..8".
        # Numeric conversion uses whole-token parsers in _coerce_types.

        # Validate and format emails
        cleaned = self._validate_emails(cleaned)

        # Validate and format phones
        cleaned = self._validate_phones(cleaned)

        # ============================================================
        # PHASE 4: DUPLICATE REMOVAL
        # ============================================================
        if self.remove_duplicates:
            cleaned = self._remove_duplicates(cleaned)

        # Standardize booleans (yes/no/y/n/true/false → True/False)
        # Boolean conversion uses whole-column checks in _coerce_types.

        # ============================================================
        # PHASE 5: DATE AND TYPE STANDARDIZATION
        # ============================================================
        if self.standardize_dates:
            cleaned = self._standardize_dates(cleaned)

        # Always apply type coercion
        if self.config.get("coerce_types", True):
            cleaned = self._coerce_types(cleaned)

        # ============================================================
        # PHASE 6: COLUMN CLEANUP
        # ============================================================
        # Clean column names
        cleaned = self._clean_column_names(cleaned)

        result = RuleEngineResult(
            cleaned_df=cleaned,
            actions=self.actions,
            rows_before=rows_before,
            rows_after=len(cleaned),
            columns_before=cols_before,
            columns_after=len(cleaned.columns),
        )

        self.logger.info(f"  Applied {len(self.actions)} cleaning rules")
        self.logger.info(f"  Rows: {rows_before:,} -> {result.rows_after:,}")
        self.logger.info(f"  Columns: {cols_before} -> {result.columns_after}")

        return result

    # ------------------------------------------------------------------
    # Internal registry map: legacy action_type -> operation registry id
    # ------------------------------------------------------------------
    _REGISTRY_MAP: Dict[str, str] = {
        "remove_rows": "remove_blank_rows",
        "remove_columns": "remove_blank_columns",
        "strip_whitespace": "trim_whitespace",
        "clean_non_printable": "remove_hidden_characters",
        "normalize_spaces": "collapse_multiple_spaces",
        "fix_empty_strings": "standardize_null_markers",
        "standardize_nulls": "standardize_null_markers",
        "standardize_case": "standardize_text_case",
        "clean_currency": "normalize_currency",
        "clean_percentages": "normalize_percentages",
        "remove_duplicates": "exact_duplicate_rows",
        "standardize_dates": "standardize_date_format",
        "coerce_types": "convert_data_types",
        "clean_column_names": "normalize_headers",
        "validate_email": "validate_email",
        "validate_phone": "validate_phone",
        "standardize_booleans": "standardize_boolean_values",
        "parse_dates": "parse_dates",
    }

    def _record_action(
        self,
        action_type: str,
        column: Optional[str],
        description: str,
        rows_affected: int,
        old_value: Optional[Any] = None,
        new_value: Optional[Any] = None,
        row_index: Optional[int] = None,
        confidence: float = 1.0,
        was_applied: bool = True,
    ):
        """Record a cleaning action producing a full audit-log entry."""
        op_id = self._REGISTRY_MAP.get(action_type, action_type)
        op = get_operation_by_id(op_id)

        op_name = op.name if op else action_type.replace("_", " ").title()
        category = op.category if op else "other"
        severity = op.risk_level if op else "low"
        is_reversible = op.reversible if op else False

        # Build explanation from template or fall back to description
        reason = description
        if op and "{" in op.explanation_template:
            try:
                reason = op.explanation_template.format(
                    old_val=str(old_value)[:30] if old_value is not None else "...",
                    new_val=str(new_value)[:30] if new_value is not None else "...",
                    column=str(column),
                    strategy="auto",
                    part="",
                    new_type="",
                    score="",
                    keys="",
                    pct="",
                    reason="",
                )
            except (KeyError, IndexError):
                reason = description

        action = CleaningAction(
            operation_id=op_id,
            operation_name=op_name,
            category=category,
            column=column,
            row_index=row_index,
            old_value=old_value,
            new_value=new_value,
            reason=reason,
            confidence=confidence,
            severity=severity,
            was_applied=was_applied,
            is_reversible=is_reversible,
            timestamp=datetime.now().isoformat(),
            rows_affected=rows_affected,
            description=description,
        )
        self.actions.append(action)
        self.logger.debug(f"  [{severity.upper()}] {op_name}: {description}")

    def _looks_like_header(self, tokens: List[Any]) -> float:
        """
        Score 0..1 for how header-like a list of tokens is.

        Real headers are non-empty, mostly non-numeric, unique, and short.
        """
        cleaned = [str(t).strip() for t in tokens]
        if not cleaned or any(
            t == "" or t.lower() in {"nan", "none", "null"} for t in cleaned
        ):
            return 0.0

        n = len(cleaned)

        def _is_numeric(value: str) -> bool:
            try:
                float(value.replace(",", "").replace("%", "").replace("$", ""))
                return True
            except ValueError:
                return False

        non_numeric_ratio = sum(0 if _is_numeric(t) else 1 for t in cleaned) / n
        unique_ratio = len({t.lower() for t in cleaned}) / n
        reasonable_len_ratio = sum(1 for t in cleaned if 1 <= len(t) <= 40) / n

        score = (
            0.5 * non_numeric_ratio + 0.3 * unique_ratio + 0.2 * reasonable_len_ratio
        )
        return round(score, 4)

    def _sanitize_packed_header(self, tokens: List[Any]) -> List[str]:
        """Turn promoted header tokens into clean, unique column names."""
        return unique_headers(tokens)

    def _split_delimiter_packed_columns(
        self, df: pd.DataFrame, profile
    ) -> pd.DataFrame:
        """
        Detect and split columns that are 'packed' with delimiters
        (Excel 'Text to Columns' equivalent).

        Schema recovery: when the packed column's *label* or its *first data row*
        looks like a real header (e.g. ``name,id,class,age,number,salary``), the
        tokens are promoted to genuine column names instead of generic
        ``col_1..col_n``. Generic names are used only when header confidence is
        low. The decision and its confidence are recorded in the audit log.
        """
        result = df.copy()
        promote_header = bool(self.config.get("promote_packed_header", False))
        header_threshold = float(self.config.get("packed_header_threshold", 0.6))

        for col_profile in profile.column_profiles:
            if not getattr(col_profile, "is_delimiter_packed", False):
                continue

            col = col_profile.name
            sep = getattr(col_profile, "suggested_delimiter", ",") or ","
            if sep not in str(col) and not self.config.get(
                "split_packed_columns", False
            ):
                continue

            try:
                if col not in result.columns:
                    continue

                import csv

                records = [
                    next(csv.reader([str(v)], delimiter=sep)) if pd.notna(v) else []
                    for v in result[col]
                ]
                split_df = pd.DataFrame(records, index=result.index)
                split_df = split_df.replace("", None)
                width = split_df.shape[1]
                if width <= 1:
                    continue

                single_column = result.shape[1] == 1

                # Candidate 1: the column label itself is the packed header
                name_tokens = [t.strip() for t in str(col).split(sep)]
                conf_from_name = (
                    self._looks_like_header(name_tokens)
                    if len(name_tokens) == width
                    else 0.0
                )

                # Candidate 2: the first data row is actually the header
                first_row_tokens = split_df.iloc[0].tolist() if len(split_df) else []
                conf_from_row = (
                    self._looks_like_header(first_row_tokens)
                    if len(first_row_tokens) == width
                    else 0.0
                )

                drop_first_row = False
                if conf_from_name >= header_threshold:
                    new_cols = self._sanitize_packed_header(name_tokens)
                    chosen_conf = conf_from_name
                    header_source = "column label"
                elif (
                    promote_header
                    and single_column
                    and conf_from_row >= header_threshold
                ):
                    new_cols = self._sanitize_packed_header(first_row_tokens)
                    drop_first_row = True
                    chosen_conf = conf_from_row
                    header_source = "first data row"
                else:
                    new_cols = [f"{col}_{i + 1}" for i in range(width)]
                    chosen_conf = 0.0
                    header_source = "generic (low header confidence)"

                split_df.columns = new_cols

                rows_dropped = 0
                if drop_first_row and single_column:
                    split_df = split_df.iloc[1:]
                    split_df.columns = new_cols
                    rows_dropped = 1
                    self._record_action(
                        "remove_header",
                        col,
                        "Removed explicitly promoted packed header row",
                        rows_affected=1,
                    )
                    result = split_df
                else:
                    col_idx = result.columns.get_loc(col)
                    if not isinstance(col_idx, (int, np.integer)):
                        col_idx = int(np.flatnonzero(np.asarray(col_idx))[0])
                    result = pd.concat(
                        [
                            result.iloc[:, :col_idx],
                            split_df,
                            result.iloc[:, col_idx + 1 :],
                        ],
                        axis=1,
                    )

                if header_source.startswith("generic"):
                    description = (
                        f"Split delimiter-packed column '{col}' into {width} generic "
                        f"columns using '{sep}' (no confident header found)"
                    )
                else:
                    description = (
                        f"Recovered schema from delimiter-packed column '{col}': "
                        f"promoted {header_source} to headers {new_cols} "
                        f"(confidence {chosen_conf:.0%}"
                        + (
                            f", dropped {rows_dropped} header row)"
                            if rows_dropped
                            else ")"
                        )
                    )

                self._record_action(
                    "text_to_columns",
                    col,
                    description=description,
                    rows_affected=len(result),
                    confidence=max(chosen_conf, 0.5),
                )
            except Exception as e:
                self.logger.warning(f"Failed to split packed column '{col}': {e}")

        return result

    def _remove_empty_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove rows that are completely empty."""
        empty_mask = df.isna().all(axis=1)
        empty_count = empty_mask.sum()

        if empty_count > 0:
            df = df[~empty_mask]
            self._record_action(
                action_type="remove_rows",
                column=None,
                description=f"Removed {empty_count} completely empty rows",
                rows_affected=empty_count,
            )

        return df

    def _remove_empty_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove columns that are completely empty."""
        empty_mask = df.isna().all()
        protected = {
            normalize_header(c) for c in self.config.get("preserve_columns", [])
        } | {normalize_header(c) for c in self.config.get("column_types", {})}
        empty_mask &= pd.Series(
            [normalize_header(c) not in protected for c in df.columns], index=df.columns
        )
        empty_cols = df.columns[empty_mask].tolist()

        if empty_cols:
            df = df.iloc[:, ~empty_mask.to_numpy()]
            self._record_action(
                action_type="remove_columns",
                column=None,
                description=f"Removed {len(empty_cols)} empty columns: {empty_cols}",
                rows_affected=0,
            )

        return df

    def _repair_unicode(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        for col_idx, col in enumerate(df.columns):
            original_col = _series_at(df, col_idx)
            if _is_text_like(original_col):
                non_null_mask = original_col.notna()
                if not non_null_mask.any():
                    continue

                cleaned_series = (
                    original_col[non_null_mask].astype(str).apply(repair_unicode)
                )
                changed_mask = original_col[non_null_mask] != cleaned_series
                changed_indices = changed_mask[changed_mask].index

                if len(changed_indices) > 0:
                    for idx in changed_indices:
                        old_val = original_col.loc[idx]
                        new_val = cleaned_series.loc[idx]
                        self._record_action(
                            "clean_text",
                            col,
                            row_index=idx,
                            old_value=old_val,
                            new_value=new_val,
                            description="Repaired Unicode (removed zero-width spaces/control chars)",
                            rows_affected=1,
                            confidence=0.95,
                        )
                    updated_col = original_col.copy()
                    updated_col.loc[changed_indices] = cleaned_series.loc[
                        changed_indices
                    ]
                    result = _replace_column_at(result, col_idx, updated_col)
        return result

    def _apply_majority_type_fixes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies word-number and spoken-digit conversions based on majority type."""
        result = df.copy()
        for col_idx, col in enumerate(df.columns):
            series = _series_at(result, col_idx)
            if not _is_text_like(series):
                continue

            info = classify_majority_type(series)
            target_type = info["target_type"]
            if "phone" in str(col).lower() or "mobile" in str(col).lower():
                target_type = "phone"
            elif (
                series.dropna()
                .map(lambda v: parse_english_number(str(v)) is not None)
                .mean()
                >= 0.7
            ):
                target_type = "numeric"
            self.logger.debug(
                f"DEBUG: Column {col} target_type={target_type} confidence={info['confidence']}"
            )
            updated_col = series.copy()
            changed = False

            if target_type == "numeric":
                # Apply word number conversion
                number_word_pattern = re.compile(
                    r"\b("
                    r"zero|one|two|three|four|five|six|seven|eight|nine|"
                    r"ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
                    r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|"
                    r"sixty|seventy|eighty|ninety|hundred|thousand|lakh|"
                    r"crore|million|billion"
                    r")\b",
                    re.IGNORECASE,
                )
                for idx, val in series.items():
                    if pd.isna(val):
                        continue
                    if isinstance(val, str) and number_word_pattern.search(val):
                        parsed = parse_english_number(val)
                        if parsed is not None:
                            self._record_action(
                                "clean_text",
                                col,
                                row_index=idx,
                                old_value=val,
                                new_value=parsed,
                                description="Converted English word number to numeric",
                                rows_affected=1,
                                confidence=0.9,
                            )
                            updated_col.loc[idx] = parsed
                            changed = True
            elif target_type == "phone":
                # Apply spoken digit conversion
                for idx, val in series.items():
                    if pd.isna(val):
                        continue
                    if isinstance(val, str) and any(c.isalpha() for c in val):
                        parsed = parse_spoken_digits(val)
                        if parsed is not None:
                            self._record_action(
                                "clean_text",
                                col,
                                row_index=idx,
                                old_value=val,
                                new_value=parsed,
                                description="Converted spoken digits to phone number string",
                                rows_affected=1,
                                confidence=0.9,
                            )
                            updated_col.loc[idx] = parsed
                            changed = True
            if changed:
                result = _replace_column_at(result, col_idx, updated_col)
        return result

    def _strip_whitespace(self, df: pd.DataFrame) -> pd.DataFrame:
        """Strip leading/trailing whitespace from string columns."""
        total_affected = 0
        object_column_indices = _text_column_indices(df)

        for col_idx in object_column_indices:
            col = df.columns[col_idx]
            series = _series_at(df, col_idx)
            # Count cells with whitespace issues
            original = series.astype(str)
            stripped = original.str.strip()
            affected = (original != stripped) & series.notna()
            affected_count = int(affected.sum())

            if affected_count > 0:
                before_sample = (
                    series.loc[affected].head(1).values[0] if affected.any() else None
                )
                df.iloc[:, col_idx] = series.apply(
                    lambda x: x.strip() if isinstance(x, str) else x
                )
                updated_series = _series_at(df, col_idx)
                after_sample = (
                    updated_series.loc[affected].head(1).values[0]
                    if affected.any()
                    else None
                )

                total_affected += affected_count
                self._record_action(
                    action_type="strip_whitespace",
                    column=col,
                    description=f"Stripped whitespace from {affected_count} values in '{col}'",
                    rows_affected=affected_count,
                    old_value=repr(before_sample)
                    if before_sample is not None
                    else None,
                    new_value=repr(after_sample) if after_sample is not None else None,
                )

        return df

    def _fix_empty_strings(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replace empty strings with NaN."""
        total_affected = 0
        object_column_indices = _text_column_indices(df)

        for col_idx in object_column_indices:
            col = df.columns[col_idx]
            series = _series_at(df, col_idx)
            empty_mask = series.astype(str).str.strip() == ""
            empty_mask = empty_mask & series.notna()
            empty_count = int(empty_mask.sum())

            if empty_count > 0:
                df.iloc[:, col_idx] = series.mask(empty_mask, np.nan)
                total_affected += empty_count
                self._record_action(
                    action_type="fix_empty_strings",
                    column=col,
                    description=f"Converted {empty_count} empty strings to null in '{col}'",
                    rows_affected=empty_count,
                    old_value="''",
                    new_value="NaN",
                )

        return df

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate rows."""
        duplicate_count = df.duplicated(keep=self.duplicate_keep).sum()

        if duplicate_count > 0:
            df = df.drop_duplicates(keep=self.duplicate_keep)
            self._record_action(
                action_type="remove_duplicates",
                column=None,
                description=f"Removed {duplicate_count} duplicate rows (keeping {self.duplicate_keep})",
                rows_affected=duplicate_count,
            )

        return df

    def _column_spec(self, col):
        configured = self.config.get("column_types", {})
        raw = configured.get(str(col), configured.get(normalize_header(col), {}))
        return {"type": raw} if isinstance(raw, str) else raw

    def _standardize_dates(self, df):
        result = df.copy()
        for i, col in enumerate(result.columns):
            series = result.iloc[:, i]
            spec = self._column_spec(col)
            if spec.get("type") in {"text", "id", "numeric", "integer", "boolean"}:
                continue
            if (
                is_identifier(col, series)
                or (
                    pd.api.types.is_numeric_dtype(series)
                    and spec.get("type") not in {"date", "datetime"}
                )
                or pd.api.types.is_datetime64_any_dtype(series)
            ):
                continue
            if (
                spec.get("type") not in {"date", "datetime"}
                and infer_column_type(series) != "datetime"
            ):
                continue
            parsed = series.map(
                lambda v: parse_date(
                    v,
                    dayfirst=spec.get("dayfirst", self.config.get("dayfirst")),
                    date_format=spec.get("format"),
                )
            )
            valid = parsed.notna() & series.notna()
            if not valid.any():
                continue
            invalid = series.notna() & ~valid
            if invalid.any():
                updated = series.astype(object).copy()
                updated.loc[valid] = parsed.loc[valid].map(lambda v: v.isoformat())
                self._record_action(
                    "date_review",
                    col,
                    description=f"Retained {int(invalid.sum())} ambiguous or invalid date values in '{col}'",
                    rows_affected=int(invalid.sum()),
                    was_applied=False,
                )
            else:
                try:
                    updated = pd.to_datetime(parsed, errors="raise")
                except (ValueError, TypeError):
                    updated = parsed.map(
                        lambda v: v.isoformat() if pd.notna(v) else None
                    )
            result = _replace_column_at(result, i, updated)
            self._record_action(
                "standardize_dates",
                col,
                description=f"Formatted {int(valid.sum())} unambiguous dates in '{col}'; preserved unparsed values",
                rows_affected=int(valid.sum()),
            )
        return result

    def _coerce_types(self, df):
        result = df.copy()
        bool_map = {
            "true": True,
            "false": False,
            "yes": True,
            "no": False,
            "y": True,
            "n": False,
            "t": True,
            "f": False,
            "on": True,
            "off": False,
        }
        for i, col in enumerate(result.columns):
            series = result.iloc[:, i]
            spec = self._column_spec(col)
            target = spec.get("type")
            if target in {"text", "id"} or is_identifier(
                col, series if target is None else None
            ):
                result = _replace_column_at(
                    result, i, series.map(lambda v: str(v) if pd.notna(v) else None)
                )
                continue
            if not _is_text_like(series) or target in {"date", "datetime"}:
                continue
            non_null = series.dropna()
            if non_null.empty:
                continue
            lowered = non_null.astype(str).str.strip().str.lower()
            mapping = (
                {**bool_map, "1": True, "0": False} if target == "boolean" else bool_map
            )
            if lowered.isin(mapping).all():
                updated = (
                    series.astype(str)
                    .str.strip()
                    .str.lower()
                    .map(mapping)
                    .astype("boolean")
                )
                result = _replace_column_at(result, i, updated)
                self._record_action(
                    "coerce_boolean",
                    col,
                    description=f"Converted '{col}' to nullable boolean",
                    rows_affected=len(non_null),
                )
                continue
            numbers = series.map(
                lambda v: parse_number(
                    v,
                    spec.get(
                        "decimal_separator", self.config.get("decimal_separator", ".")
                    ),
                    spec.get(
                        "thousands_separator",
                        self.config.get("thousands_separator", ","),
                    ),
                )
            )
            if numbers[series.notna()].notna().all():
                if (
                    target == "integer"
                    and not numbers.dropna().map(lambda v: float(v).is_integer()).all()
                ):
                    continue
                if (
                    numbers.dropna()
                    .map(lambda v: float(v).is_integer() and -(2**63) <= v < 2**63)
                    .all()
                ):
                    updated = pd.Series(
                        pd.array(numbers, dtype="Int64"), index=series.index
                    )
                else:
                    updated = pd.to_numeric(numbers)
                result = _replace_column_at(result, i, updated)
                self._record_action(
                    "coerce_numeric",
                    col,
                    description=f"Converted complete numeric tokens in '{col}' without dropping values",
                    rows_affected=len(non_null),
                )
            elif target in {"numeric", "integer"}:
                self._record_action(
                    "numeric_review",
                    col,
                    description=f"Retained mixed or invalid numeric values in '{col}' for review",
                    rows_affected=int((series.notna() & numbers.isna()).sum()),
                    was_applied=False,
                )
        return result

    def _clean_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and standardize column names."""
        original_names = list(df.columns)

        final_names = unique_headers(df.columns)

        # Check if any names changed
        changed = [
            i
            for i, (old, new) in enumerate(zip(original_names, final_names))
            if old != new
        ]

        if changed:
            df.columns = final_names
            self._record_action(
                action_type="clean_column_names",
                column=None,
                description=f"Cleaned {len(changed)} column names",
                rows_affected=0,
                old_value=str(original_names[:3]),
                new_value=str(final_names[:3]),
            )

        return df

    # ========================================================================
    # NEW METHODS: Power BI / Excel / Tableau Operations
    # ========================================================================

    def _clean_non_printable(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove non-printable characters (Excel CLEAN function equivalent)."""
        total_affected = 0
        object_column_indices = _text_column_indices(df)

        for col_idx in object_column_indices:
            col = df.columns[col_idx]
            series = _series_at(df, col_idx)
            # Pattern for non-printable characters (ASCII 0-31 except tab/newline)
            pattern = r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"

            mask = series.astype(str).str.contains(pattern, regex=True, na=False)
            affected_count = int(mask.sum())

            if affected_count > 0:
                df.iloc[:, col_idx] = series.apply(
                    lambda x: re.sub(pattern, "", str(x)) if pd.notna(x) else x
                )
                total_affected += affected_count
                self._record_action(
                    action_type="clean_non_printable",
                    column=col,
                    description=f"Removed non-printable characters from {affected_count} values in '{col}'",
                    rows_affected=affected_count,
                )

        return df

    def _normalize_spaces(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize multiple spaces to single space (Power BI Text.Clean equivalent)."""
        total_affected = 0
        object_column_indices = _text_column_indices(df)

        for col_idx in object_column_indices:
            col = df.columns[col_idx]
            series = _series_at(df, col_idx)
            original = series.astype(str)
            # Replace multiple spaces with single space
            normalized = original.str.replace(r"\s+", " ", regex=True)

            mask = (original != normalized) & series.notna()
            affected_count = int(mask.sum())

            if affected_count > 0:
                df.iloc[:, col_idx] = series.apply(
                    lambda x: (
                        re.sub(r"\s+", " ", str(x))
                        if pd.notna(x) and isinstance(x, str)
                        else x
                    )
                )
                total_affected += affected_count
                self._record_action(
                    action_type="normalize_spaces",
                    column=col,
                    description=f"Normalized multiple spaces to single space in {affected_count} values in '{col}'",
                    rows_affected=affected_count,
                )

        return df

    def _standardize_nulls(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize various null representations to proper NaN."""
        null_patterns = self.config.get(
            "null_markers", ["", "null", "none", "nan", "n/a"]
        )

        total_affected = 0

        for col_idx in _text_column_indices(df):
            col = df.columns[col_idx]
            series = _series_at(df, col_idx)
            mask = series.astype(str).str.lower().str.strip().isin(null_patterns)
            affected_count = mask.sum()

            if affected_count > 0:
                updated_col = series.copy()
                updated_col.loc[mask] = np.nan
                df = _replace_column_at(df, col_idx, updated_col)
                total_affected += affected_count
                self._record_action(
                    action_type="standardize_nulls",
                    column=col,
                    description=f"Converted {affected_count} null-like values (NA, N/A, NULL, etc.) to proper null in '{col}'",
                    rows_affected=affected_count,
                )

        return df

    def _standardize_case(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize case for categorical columns (Title Case for names, etc.)."""
        for col_idx in _text_column_indices(df):
            col = df.columns[col_idx]
            series = _series_at(df, col_idx)
            non_null = series.dropna()

            if len(non_null) == 0:
                continue

            # Check if it's likely a categorical column with inconsistent case
            unique_values = non_null.astype(str).str.strip()
            unique_lower = unique_values.str.lower().nunique()
            unique_original = unique_values.nunique()

            # If lowercasing reduces unique count significantly, there's case inconsistency
            if unique_original > unique_lower and unique_lower < 100:
                # Group values by lowercase version and pick most common form
                value_counts = unique_values.value_counts()
                case_map = {}

                for val in unique_values.unique():
                    lower_val = str(val).lower()
                    if lower_val not in case_map:
                        # Find all variations of this value
                        variations = [
                            v
                            for v in unique_values.unique()
                            if str(v).lower() == lower_val
                        ]
                        # Pick the one with highest count
                        best = max(variations, key=lambda x: value_counts.get(x, 0))
                        for var in variations:
                            case_map[var] = best

                # Count actual changes
                changes = sum(
                    1
                    for val in series.dropna()
                    if str(val) in case_map and str(val) != case_map.get(str(val))
                )

                if changes > 0:
                    updated_col = series.apply(
                        lambda x: case_map.get(str(x), x) if pd.notna(x) else x
                    )
                    df = _replace_column_at(df, col_idx, updated_col)
                    self._record_action(
                        action_type="standardize_case",
                        column=col,
                        description=f"Standardized case inconsistencies in {changes} values in '{col}'",
                        rows_affected=changes,
                    )

        return df

    def _standardize_common_categories(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fix common categorical noise in exported business/reference fields."""
        result = df.copy()

        for col_idx in _text_column_indices(result):
            col = result.columns[col_idx]
            series = _series_at(result, col_idx)
            name = str(col).lower().strip()

            if "country" not in name:
                continue

            aliases = self.config.get("category_aliases", {}).get(str(col), {})

            def clean_country(value):
                return aliases.get(str(value), value) if pd.notna(value) else value

            cleaned = series.apply(clean_country)
            changed_mask = (series.astype(str) != cleaned.astype(str)) & series.notna()
            changed_count = int(changed_mask.sum())
            if changed_count:
                result = _replace_column_at(result, col_idx, cleaned)
                self._record_action(
                    action_type="standardize_category",
                    column=col,
                    description=f"Standardized {changed_count} country/category values in '{col}'",
                    rows_affected=changed_count,
                    confidence=0.9,
                )

        return result

    def _clean_currency_symbols(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove currency symbols from numeric columns ($, €, £, ¥, etc.)."""
        currency_pattern = r"^[\$€£¥₹₽₩฿]\s*"
        trailing_pattern = r"\s*[\$€£¥₹₽₩฿]$"

        for col_idx in _text_column_indices(df):
            col = df.columns[col_idx]
            series = _series_at(df, col_idx)
            non_null = series.dropna().astype(str)

            # Check if column contains currency symbols
            has_currency = non_null.str.contains(
                currency_pattern, regex=True, na=False
            ).any()
            has_trailing = non_null.str.contains(
                trailing_pattern, regex=True, na=False
            ).any()

            if has_currency or has_trailing:
                affected_count = non_null.str.contains(
                    currency_pattern + "|" + trailing_pattern, regex=True, na=False
                ).sum()

                if affected_count > 0:
                    # Remove currency symbols
                    updated_col = series.apply(
                        lambda x: (
                            re.sub(
                                currency_pattern,
                                "",
                                re.sub(trailing_pattern, "", str(x)),
                            ).strip()
                            if pd.notna(x)
                            else x
                        )
                    )
                    df = _replace_column_at(df, col_idx, updated_col)
                    self._record_action(
                        action_type="clean_currency",
                        column=col,
                        description=f"Removed currency symbols from {affected_count} values in '{col}'",
                        rows_affected=affected_count,
                    )

        return df

    def _clean_percentages(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert percentage strings to decimal values (e.g., '50%' -> 0.5)."""
        percentage_pattern = r"^([+-]?[\d,\.]+)\s*%$"

        for col_idx in _text_column_indices(df):
            col = df.columns[col_idx]
            series = _series_at(df, col_idx)
            non_null = series.dropna().astype(str)

            # Check if column contains percentage values
            matches = non_null.str.match(percentage_pattern, na=False)
            affected_count = matches.sum()

            if (
                affected_count == len(non_null) and affected_count > 0
            ):  # At least 50% are percentages

                def convert_pct(x):
                    if pd.isna(x):
                        return x
                    match = re.match(percentage_pattern, str(x).strip())
                    if match:
                        try:
                            return float(match.group(1).replace(",", "")) / 100
                        except Exception:
                            return x
                    return x

                updated_col = series.apply(convert_pct)
                df = _replace_column_at(df, col_idx, updated_col)
                self._record_action(
                    action_type="clean_percentages",
                    column=col,
                    description=f"Converted {affected_count} percentage values to decimals in '{col}' (e.g., 50% → 0.5)",
                    rows_affected=affected_count,
                )

        return df

    def _validate_emails(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and lowercase emails, replacing invalid ones with NaN."""
        email_pattern = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
        for col_idx, col in enumerate(df.columns):
            series = _series_at(df, col_idx)
            if not _is_text_like(series):
                continue
            if "email" in col.lower():
                non_null = series.dropna().astype(str).str.strip()
                matches = non_null.str.match(email_pattern)
                updated_col = series.copy()
                changed = False

                # Lowercase valid emails
                if len(non_null) > 0:
                    lowered = non_null.str.lower()
                    for idx in non_null[matches].index:
                        old_value = series.loc[idx]
                        new_value = lowered.loc[idx]
                        if str(old_value) != str(new_value):
                            updated_col.loc[idx] = new_value
                            changed = True
                            self._record_action(
                                action_type="validate_email",
                                column=col,
                                row_index=idx,
                                old_value=old_value,
                                new_value=new_value,
                                description=f"Lowercased valid email in '{col}'",
                                rows_affected=1,
                            )

                invalid_indices = non_null[~matches].index
                for idx in invalid_indices:
                    old_value = series.loc[idx]
                    self._record_action(
                        action_type="validate_email",
                        column=col,
                        row_index=idx,
                        old_value=old_value,
                        new_value=old_value,
                        was_applied=False,
                        description=f"Retained badly formatted email in '{col}'",
                        rows_affected=1,
                        confidence=0.95,
                    )
                if changed:
                    df = _replace_column_at(df, col_idx, updated_col)
        return df

    def _validate_phones(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize phone numbers by stripping non-numeric characters."""
        for col_idx in _text_column_indices(df):
            col = df.columns[col_idx]
            series = _series_at(df, col_idx)
            if (
                "phone" in col.lower()
                or "mobile" in col.lower()
                or "fax" in col.lower()
            ):
                non_null = series.dropna().astype(str)
                # Strip everything except digits and +
                cleaned = non_null.apply(
                    lambda x: (
                        re.sub(r"[\s().-]", "", x)
                        if re.fullmatch(r"\+?[\d\s().-]{7,25}", x)
                        else x
                    )
                )
                affected = cleaned != non_null
                affected_count = affected.sum()

                if affected_count > 0:
                    updated_col = series.copy()
                    updated_col.loc[non_null.index] = cleaned
                    df = _replace_column_at(df, col_idx, updated_col)
                    self._record_action(
                        action_type="validate_phone",
                        column=col,
                        description=f"Standardized {affected_count} phone numbers in '{col}'",
                        rows_affected=affected_count,
                    )
        return df


def apply_rules(
    df: pd.DataFrame, config: Optional[Dict[str, Any]] = None
) -> RuleEngineResult:
    """
    Convenience function to apply rule-based cleaning.

    Args:
        df: DataFrame to clean
        config: Optional configuration

    Returns:
        RuleEngineResult
    """
    engine = RuleEngine(config)
    return engine.clean(df)
