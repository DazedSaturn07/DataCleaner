"""
Rule Engine for the Hybrid Intelligent Dataset Cleaner.
Provides deterministic, rule-based cleaning operations.
"""

import csv
import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .parsing import (
    has_explicit_time,
    is_identifier,
    normalize_header,
    parse_date,
    parse_number,
    unique_headers,
)
from .preprocessing_registry import get_operation_by_id
from .profiler import DataProfiler
from .type_classifier import classify_majority_type
from .utils import get_logger, infer_column_type
from .utils import replace_column_at as _replace_column_at
from .utils import series_at as _series_at
from .value_parsers import parse_english_number, parse_spoken_digits, repair_unicode

NON_PRINTABLE = r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
CURRENCY_LEADING = r"^[\$€£¥₹₽₩฿]\s*"
CURRENCY_TRAILING = r"\s*[\$€£¥₹₽₩฿]$"
PERCENTAGE = re.compile(r"^([+-]?[\d,\.]+)\s*%$")
EMAIL = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
PHONE = re.compile(r"\+?[\d\s().-]{7,25}")
NUMBER_WORDS = re.compile(
    r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
    r"thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|lakh|"
    r"crore|million|billion)\b",
    re.IGNORECASE,
)
DEFAULT_NULL_MARKERS = ["", "null", "none", "nan", "n/a"]
BOOLEAN_MAP = {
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


def _is_text_like(series: pd.Series) -> bool:
    """True for classic object columns and pandas string-backed columns."""
    return pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(
        series.dtype
    )


def _text_column_indices(df: pd.DataFrame) -> List[int]:
    """Column positions that should be treated as text-like."""
    return [idx for idx in range(df.shape[1]) if _is_text_like(_series_at(df, idx))]


def _as_object_text(df: pd.DataFrame) -> pd.DataFrame:
    """Copy df with string/categorical columns as object, so any value can be stored."""
    result = df.copy()
    for idx in range(result.shape[1]):
        dtype = result.iloc[:, idx].dtype
        if isinstance(dtype, (pd.StringDtype, pd.CategoricalDtype)):
            result.isetitem(idx, result.iloc[:, idx].astype(object))
    return result


def _is_str(value: Any) -> bool:
    return isinstance(value, str)


def _identifier_text(value: Any) -> Optional[str]:
    """Identifiers stay text; integral floats lose the spurious '.0'."""
    if pd.isna(value):
        return None
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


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

        if self.severity not in {"low", "medium", "high", "critical"}:
            self.severity = "low"
        self.confidence = float(max(0.0, min(1.0, self.confidence)))
        self.rows_affected = int(self.rows_affected)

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

    Value-level fixes are audited once per column (count plus one sample), so
    the audit log stays small on large files.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.logger = get_logger()
        self.config = config or {}
        self.actions: List[CleaningAction] = []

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

        Args:
            df: DataFrame to clean
            profile: Optional pre-calculated dataset profile

        Returns:
            RuleEngineResult with cleaned data and actions
        """
        self.logger.info("[bold cyan]Rule Engine:[/] Starting rule-based cleaning")
        self.actions = []

        if profile is None:
            profile = DataProfiler().profile(df, "internal_temp")

        rows_before = len(df)
        cols_before = len(df.columns)
        cleaned = _as_object_text(df)

        # PHASE 1: structure
        cleaned = self._split_delimiter_packed_columns(cleaned, profile)
        if self.remove_empty_rows:
            cleaned = self._remove_empty_rows(cleaned)
        if self.remove_empty_cols:
            cleaned = self._remove_empty_columns(cleaned)

        # PHASE 2: text cleaning
        if self.strip_whitespace:
            cleaned = self._strip_whitespace(cleaned)
        if self.config.get("clean_non_printable", True):
            cleaned = self._clean_non_printable(cleaned)
        if self.config.get("normalize_spaces", True):
            cleaned = self._normalize_spaces(cleaned)
        if self.fix_empty_strings:
            cleaned = self._fix_empty_strings(cleaned)
        if self.config.get("repair_unicode", True):
            cleaned = self._repair_unicode(cleaned)
        if self.config.get("standardize_nulls", True):
            cleaned = self._standardize_nulls(cleaned)

        # Null markers such as "N/A" may have emptied more rows/columns.
        if self.remove_empty_rows and len(cleaned.columns) > 1:
            cleaned = self._remove_empty_rows(cleaned)
        if self.remove_empty_cols:
            cleaned = self._remove_empty_columns(cleaned)

        # PHASE 3: value standardization (explicit options first)
        if self.config.get("convert_word_numbers", False):
            cleaned = self._apply_majority_type_fixes(cleaned)
        if self.normalize_case:
            cleaned = self._standardize_case(cleaned)
        if self.config.get("category_aliases"):
            cleaned = self._apply_category_aliases(cleaned)
        if self.config.get("strip_currency_symbols", False):
            cleaned = self._clean_currency_symbols(cleaned)
        cleaned = self._clean_percentages(cleaned)
        cleaned = self._validate_emails(cleaned)
        cleaned = self._validate_phones(cleaned)

        # PHASE 4: duplicates (explicit decision)
        if self.remove_duplicates:
            cleaned = self._remove_duplicates(cleaned)

        # PHASE 5: dates and types
        if self.standardize_dates:
            cleaned = self._standardize_dates(cleaned)
        if self.config.get("coerce_types", True):
            cleaned = self._coerce_types(cleaned)

        # PHASE 6: headers
        cleaned = self._clean_column_names(cleaned)
        if self.config.get("derive_sales_totals", False):
            cleaned = self._derive_sales_totals(cleaned)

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
    # Audit log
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
        "clean_column_names": "normalize_headers",
        "validate_email": "validate_email",
        "validate_phone": "validate_phone",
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
        severity = op.risk_level if op else "low"
        action = CleaningAction(
            operation_id=op_id,
            operation_name=op.name if op else action_type.replace("_", " ").title(),
            category=op.category if op else "other",
            column=column,
            row_index=row_index,
            old_value=old_value,
            new_value=new_value,
            reason=description,
            confidence=confidence,
            severity=severity,
            was_applied=was_applied,
            is_reversible=op.reversible if op else False,
            timestamp=datetime.now().isoformat(),
            rows_affected=rows_affected,
            description=description,
        )
        self.actions.append(action)
        self.logger.debug(
            f"  [{severity.upper()}] {action.operation_name}: {description}"
        )

    def _fix_text_column(
        self,
        df: pd.DataFrame,
        col_idx: int,
        transform: Callable[[pd.Series], pd.Series],
        action_type: str,
        description: str,
        confidence: float = 1.0,
    ) -> pd.DataFrame:
        """Apply a vectorized string transform to the str cells of one column.

        ``description`` may use ``{count}`` and ``{column}``. One audit record
        is written with the changed count and the first changed value.
        """
        series = _series_at(df, col_idx)
        is_text = series.map(_is_str).to_numpy(dtype=bool)
        if not is_text.any():
            return df
        original = series[is_text]
        fixed = transform(original)
        changed = (fixed != original).to_numpy(dtype=bool)
        count = int(changed.sum())
        if count == 0:
            return df
        values = series.to_numpy(dtype=object, copy=True)
        values[np.flatnonzero(is_text)] = fixed.to_numpy(dtype=object)
        first = int(np.flatnonzero(changed)[0])
        col = df.columns[col_idx]
        self._record_action(
            action_type,
            col,
            description.format(count=count, column=col),
            rows_affected=count,
            old_value=repr(original.iloc[first]),
            new_value=repr(fixed.iloc[first]),
            confidence=confidence,
        )
        return _replace_column_at(df, col_idx, values)

    def _fix_text_columns(self, df, transform, action_type, description, **kwargs):
        for col_idx in _text_column_indices(df):
            df = self._fix_text_column(
                df, col_idx, transform, action_type, description, **kwargs
            )
        return df

    # ------------------------------------------------------------------
    # Structure
    # ------------------------------------------------------------------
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

    def _split_delimiter_packed_columns(
        self, df: pd.DataFrame, profile
    ) -> pd.DataFrame:
        """
        Split columns 'packed' with delimiters (Excel 'Text to Columns').

        A packed header in the column label is promoted to real column names.
        Splitting ordinary columns needs ``split_packed_columns``; promoting the
        first data row needs ``promote_packed_header``. Generic ``col_1..n``
        names are used when header confidence is low.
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

                records = [
                    next(csv.reader([str(v)], delimiter=sep)) if pd.notna(v) else []
                    for v in result[col]
                ]
                split_df = pd.DataFrame(records, index=result.index, dtype=object)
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
                    new_cols = unique_headers(name_tokens)
                    chosen_conf = conf_from_name
                    header_source = "column label"
                elif (
                    promote_header
                    and single_column
                    and conf_from_row >= header_threshold
                ):
                    new_cols = unique_headers(first_row_tokens)
                    drop_first_row = True
                    chosen_conf = conf_from_row
                    header_source = "first data row"
                else:
                    new_cols = [f"{col}_{i + 1}" for i in range(width)]
                    chosen_conf = 0.0
                    header_source = "generic (low header confidence)"

                split_df.columns = new_cols

                rows_dropped = 0
                if drop_first_row:
                    split_df = split_df.iloc[1:]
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
        empty_count = int(empty_mask.sum())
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
        """Remove columns that are completely empty, except protected ones."""
        empty_mask = df.isna().all()
        protected = {
            normalize_header(c) for c in self.config.get("preserve_columns", [])
        } | {normalize_header(c) for c in self.config.get("column_types", {})}
        empty_mask &= pd.Series(
            [normalize_header(c) not in protected for c in df.columns], index=df.columns
        )
        empty_cols = df.columns[empty_mask.to_numpy()].tolist()
        if empty_cols:
            df = df.iloc[:, ~empty_mask.to_numpy()]
            self._record_action(
                action_type="remove_columns",
                column=None,
                description=f"Removed {len(empty_cols)} empty columns: {empty_cols}",
                rows_affected=0,
            )
        return df

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove exact duplicate rows."""
        duplicate_count = int(df.duplicated(keep=self.duplicate_keep).sum())
        if duplicate_count > 0:
            df = df.drop_duplicates(keep=self.duplicate_keep)
            self._record_action(
                action_type="remove_duplicates",
                column=None,
                description=f"Removed {duplicate_count} duplicate rows (keeping {self.duplicate_keep})",
                rows_affected=duplicate_count,
            )
        return df

    # ------------------------------------------------------------------
    # Text cleaning
    # ------------------------------------------------------------------
    def _strip_whitespace(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._fix_text_columns(
            df,
            lambda s: s.str.strip(),
            "strip_whitespace",
            "Stripped whitespace from {count} values in '{column}'",
        )

    def _clean_non_printable(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove ASCII control characters (Excel CLEAN); keeps tab and newlines."""
        return self._fix_text_columns(
            df,
            lambda s: s.str.replace(NON_PRINTABLE, "", regex=True),
            "clean_non_printable",
            "Removed non-printable characters from {count} values in '{column}'",
        )

    def _normalize_spaces(self, df: pd.DataFrame) -> pd.DataFrame:
        """Collapse whitespace runs to one space (Power Query Text.Clean style)."""
        return self._fix_text_columns(
            df,
            lambda s: s.str.replace(r"\s+", " ", regex=True),
            "normalize_spaces",
            "Normalized repeated whitespace in {count} values in '{column}'",
        )

    def _repair_unicode(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._fix_text_columns(
            df,
            lambda s: s.map(repair_unicode),
            "clean_text",
            "Repaired Unicode in {count} values in '{column}' (mojibake, zero-width and control characters)",
            confidence=0.95,
        )

    def _fix_empty_strings(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replace empty or whitespace-only strings with null."""
        for col_idx in _text_column_indices(df):
            series = _series_at(df, col_idx)
            blank = series.map(lambda v: _is_str(v) and not v.strip()).to_numpy(
                dtype=bool
            )
            count = int(blank.sum())
            if count:
                values = series.to_numpy(dtype=object, copy=True)
                values[blank] = np.nan
                df = _replace_column_at(df, col_idx, values)
                col = df.columns[col_idx]
                self._record_action(
                    action_type="fix_empty_strings",
                    column=col,
                    description=f"Converted {count} empty strings to null in '{col}'",
                    rows_affected=count,
                    old_value="''",
                    new_value="NaN",
                )
        return df

    def _standardize_nulls(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert configured null markers (case-insensitive) to real nulls."""
        markers = {
            str(m).strip().lower()
            for m in self.config.get("null_markers", DEFAULT_NULL_MARKERS)
        }
        for col_idx in _text_column_indices(df):
            series = _series_at(df, col_idx)
            mask = series.map(
                lambda v: _is_str(v) and v.strip().lower() in markers
            ).to_numpy(dtype=bool)
            count = int(mask.sum())
            if count:
                values = series.to_numpy(dtype=object, copy=True)
                values[mask] = np.nan
                df = _replace_column_at(df, col_idx, values)
                col = df.columns[col_idx]
                self._record_action(
                    action_type="standardize_nulls",
                    column=col,
                    description=f"Converted {count} null markers to null in '{col}'",
                    rows_affected=count,
                )
        return df

    # ------------------------------------------------------------------
    # Value standardization
    # ------------------------------------------------------------------
    def _apply_majority_type_fixes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert English word numbers and spoken phone digits (opt-in)."""
        for col_idx in _text_column_indices(df):
            col = df.columns[col_idx]
            series = _series_at(df, col_idx)
            if "phone" in str(col).lower() or "mobile" in str(col).lower():
                target = "phone"
            elif (
                series.dropna()
                .map(lambda v: parse_english_number(str(v)) is not None)
                .mean()
                >= 0.7
            ):
                target = "numeric"
            else:
                target = classify_majority_type(series)["target_type"]

            if target == "numeric":

                def convert(value):
                    if _is_str(value) and NUMBER_WORDS.search(value):
                        parsed = parse_english_number(value)
                        return value if parsed is None else parsed
                    return value

                description = (
                    "Converted {count} English word numbers to numbers in '{column}'"
                )
            elif target == "phone":

                def convert(value):
                    if _is_str(value) and any(c.isalpha() for c in value):
                        parsed = parse_spoken_digits(value)
                        return value if parsed is None else parsed
                    return value

                description = "Converted {count} spoken digit sequences to phone numbers in '{column}'"
            else:
                continue

            df = self._fix_text_column(
                df,
                col_idx,
                lambda s: s.map(convert).astype(object),
                "clean_text",
                description,
                confidence=0.9,
            )
        return df

    def _standardize_case(self, df: pd.DataFrame) -> pd.DataFrame:
        """Use the most frequent casing for case-only variants (opt-in)."""
        for col_idx in _text_column_indices(df):
            series = _series_at(df, col_idx)
            text = series[series.map(_is_str).to_numpy(dtype=bool)]
            if text.empty:
                continue
            lowered = text.str.lower()
            if text.nunique() <= lowered.nunique() or lowered.nunique() >= 100:
                continue
            counts = text.value_counts()
            preferred = {}
            for value, _count in counts.items():  # most frequent first
                preferred.setdefault(value.lower(), value)
            df = self._fix_text_column(
                df,
                col_idx,
                lambda s: s.map(lambda v: preferred.get(v.lower(), v)),
                "standardize_case",
                "Standardized case inconsistencies in {count} values in '{column}'",
            )
        return df

    def _apply_category_aliases(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replace values using explicit per-column alias maps (category_aliases)."""
        configured = self.config.get("category_aliases", {})
        aliases_by_column = {normalize_header(k): v for k, v in configured.items()}
        for col_idx in _text_column_indices(df):
            col = df.columns[col_idx]
            aliases = configured.get(str(col)) or aliases_by_column.get(
                normalize_header(col)
            )
            if not aliases:
                continue
            df = self._fix_text_column(
                df,
                col_idx,
                lambda s: s.map(lambda v: aliases.get(v, v)),
                "standardize_category",
                "Applied configured aliases to {count} values in '{column}'",
            )
        return df

    def _clean_currency_symbols(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove leading/trailing currency symbols ($, €, £, ¥, …) (opt-in)."""
        return self._fix_text_columns(
            df,
            lambda s: (
                s.str.replace(CURRENCY_TRAILING, "", regex=True)
                .str.replace(CURRENCY_LEADING, "", regex=True)
                .str.strip()
            ),
            "clean_currency",
            "Removed currency symbols from {count} values in '{column}'",
        )

    def _clean_percentages(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert a column made only of percentage tokens to decimals (50% -> 0.5)."""
        for col_idx in _text_column_indices(df):
            col = df.columns[col_idx]
            series = _series_at(df, col_idx)
            non_null = series.dropna().astype(str).str.strip()
            if non_null.empty or not non_null.str.match(PERCENTAGE.pattern).all():
                continue

            def convert(value):
                if pd.isna(value):
                    return value
                number = parse_number(PERCENTAGE.match(str(value).strip()).group(1))
                return value if number is None else number / 100

            converted = series.map(convert)
            if converted.dropna().map(lambda v: isinstance(v, str)).any():
                continue  # an unparseable token such as "1.2.3%": keep the column
            df = _replace_column_at(df, col_idx, converted.astype(float))
            self._record_action(
                action_type="clean_percentages",
                column=col,
                description=f"Converted {len(non_null)} percentage values to decimals in '{col}' (e.g., 50% → 0.5)",
                rows_affected=len(non_null),
            )
        return df

    def _validate_emails(self, df: pd.DataFrame) -> pd.DataFrame:
        """Lowercase valid emails; keep invalid ones unchanged and audit them."""
        for col_idx in _text_column_indices(df):
            col = df.columns[col_idx]
            if "email" not in str(col).lower():
                continue
            series = _series_at(df, col_idx)
            text = series[series.map(_is_str).to_numpy(dtype=bool)]
            invalid = int((~text.str.strip().str.match(EMAIL)).sum())
            df = self._fix_text_column(
                df,
                col_idx,
                lambda s: s.where(~s.str.strip().str.match(EMAIL), s.str.lower()),
                "validate_email",
                "Lowercased {count} valid emails in '{column}'",
            )
            if invalid:
                sample = text[~text.str.strip().str.match(EMAIL)].iloc[0]
                self._record_action(
                    action_type="validate_email",
                    column=col,
                    old_value=sample,
                    new_value=sample,
                    was_applied=False,
                    description=f"Retained {invalid} badly formatted emails in '{col}' for review",
                    rows_affected=invalid,
                    confidence=0.95,
                )
        return df

    def _validate_phones(self, df: pd.DataFrame) -> pd.DataFrame:
        """Strip spaces, dots, dashes and brackets from well-formed phone numbers."""
        for col_idx in _text_column_indices(df):
            name = str(df.columns[col_idx]).lower()
            if not any(t in name for t in ("phone", "mobile", "fax")):
                continue
            df = self._fix_text_column(
                df,
                col_idx,
                lambda s: s.map(
                    lambda v: re.sub(r"[\s().-]", "", v) if PHONE.fullmatch(v) else v
                ),
                "validate_phone",
                "Standardized {count} phone numbers in '{column}'",
            )
        return df

    # ------------------------------------------------------------------
    # Dates and types
    # ------------------------------------------------------------------
    def _column_spec(self, col):
        configured = self.config.get("column_types", {})
        raw = configured.get(str(col), configured.get(normalize_header(col), {}))
        return {"type": raw} if isinstance(raw, str) else raw

    def _standardize_dates(self, df):
        result = df
        for i, col in enumerate(result.columns):
            series = result.iloc[:, i]
            spec = self._column_spec(col)
            declared = spec.get("type")
            if declared in {"text", "id", "numeric", "integer", "boolean"}:
                continue
            if (
                is_identifier(col, series)
                or (
                    pd.api.types.is_numeric_dtype(series)
                    and declared not in {"date", "datetime"}
                )
                or pd.api.types.is_datetime64_any_dtype(series)
            ):
                continue
            if (
                declared not in {"date", "datetime"}
                and infer_column_type(series) != "datetime"
            ):
                continue
            dayfirst = spec.get("dayfirst", self.config.get("dayfirst"))
            parsed = series.map(
                lambda v: parse_date(
                    v, dayfirst=dayfirst, date_format=spec.get("format")
                )
            )
            valid = parsed.notna() & series.notna()
            if not valid.any():
                continue
            invalid = series.notna() & ~valid
            updated = series.astype(object).copy()
            timed = valid & series.map(has_explicit_time)
            updated.loc[valid & ~timed] = parsed.loc[valid & ~timed].map(
                lambda value: value.date()
            )
            updated.loc[timed] = parsed.loc[timed]
            if invalid.any():
                self._record_action(
                    "date_review",
                    col,
                    description=f"Retained {int(invalid.sum())} ambiguous or invalid date values in '{col}'",
                    rows_affected=int(invalid.sum()),
                    was_applied=False,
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
        result = df
        for i, col in enumerate(result.columns):
            series = result.iloc[:, i]
            spec = self._column_spec(col)
            target = spec.get("type")
            if target in {"text", "id"} or (
                target is None and is_identifier(col, series)
            ):
                result = _replace_column_at(
                    result,
                    i,
                    np.array([_identifier_text(v) for v in series], dtype=object),
                )
                continue
            if not _is_text_like(series) or target in {"date", "datetime"}:
                continue
            non_null = series.dropna()
            if non_null.empty:
                continue
            lowered = non_null.astype(str).str.strip().str.lower()
            mapping = (
                {**BOOLEAN_MAP, "1": True, "0": False}
                if target == "boolean"
                else BOOLEAN_MAP
            )
            if lowered.isin(mapping).all():
                updated = series.map(
                    lambda v: mapping[str(v).strip().lower()] if pd.notna(v) else None
                ).astype("boolean")
                result = _replace_column_at(result, i, updated)
                self._record_action(
                    "coerce_boolean",
                    col,
                    description=f"Converted '{col}' to nullable boolean",
                    rows_affected=len(non_null),
                )
                continue
            decimal = spec.get(
                "decimal_separator", self.config.get("decimal_separator", ".")
            )
            thousands = spec.get(
                "thousands_separator", self.config.get("thousands_separator", ",")
            )
            numbers = series.map(lambda v: parse_number(v, decimal, thousands))
            if numbers[series.notna()].notna().all():
                present = numbers.dropna()
                integral = present.map(lambda v: float(v).is_integer()).all()
                if target == "integer" and not integral:
                    self._record_action(
                        "numeric_review",
                        col,
                        description=f"Retained non-integer values in integer column '{col}' for review",
                        rows_affected=int(
                            (~present.map(lambda v: float(v).is_integer())).sum()
                        ),
                        was_applied=False,
                    )
                    continue
                if integral and present.map(lambda v: -(2**63) <= v < 2**63).all():
                    updated = pd.array(
                        [None if pd.isna(v) else int(v) for v in numbers], dtype="Int64"
                    )
                else:
                    updated = pd.to_numeric(numbers).astype(float)
                result = _replace_column_at(result, i, updated)
                self._record_action(
                    "coerce_numeric",
                    col,
                    description=f"Converted complete numeric tokens in '{col}' without dropping values",
                    rows_affected=len(non_null),
                )
            elif target in {"numeric", "integer"} or (
                target is None
                and classify_majority_type(series)["target_type"] == "numeric"
            ):
                valid = numbers.notna()
                if target == "integer":
                    valid &= numbers.mod(1).eq(0)
                if valid.any():
                    updated = series.astype(object).copy()
                    updated.loc[valid] = numbers.loc[valid]
                    result = _replace_column_at(result, i, updated)
                    self._record_action(
                        "coerce_numeric",
                        col,
                        description=f"Converted {int(valid.sum())} valid numbers in '{col}'",
                        rows_affected=int(valid.sum()),
                    )
                self._record_action(
                    "numeric_review",
                    col,
                    description=f"Retained mixed or invalid numeric values in '{col}' for review",
                    rows_affected=int((series.notna() & ~valid).sum()),
                    was_applied=False,
                )
        return result

    def _derive_sales_totals(self, df):
        columns = ["quantity", "price_per_unit", "total_spent"]
        if not set(columns).issubset(df.columns):
            return df
        recovered = df["total_spent"].astype(object).copy()
        declared = [self._column_spec(col) for col in columns]

        def number(value, spec):
            return parse_number(
                value,
                spec.get(
                    "decimal_separator", self.config.get("decimal_separator", ".")
                ),
                spec.get(
                    "thousands_separator", self.config.get("thousands_separator", ",")
                ),
            )

        # The rule is opt-in. Only blanks and known missing-value tokens qualify.
        for pos, (quantity, price, total) in enumerate(
            df[columns].itertuples(index=False, name=None)
        ):
            if not (
                pd.isna(total) or str(total).strip().upper() in {"ERROR", "UNKNOWN"}
            ):
                continue
            qty = number(quantity, declared[0])
            unit = number(price, declared[1])
            if qty is None or unit is None:
                continue
            calculated = Decimal(str(qty)) * Decimal(str(unit))
            value = parse_number(str(calculated))
            if value is None:
                continue
            recovered.iloc[pos] = value
            self._record_action(
                "derive_sales_total",
                "total_spent",
                "Calculated total spent from quantity × unit price",
                rows_affected=1,
                row_index=pos,
                old_value=None if pd.isna(total) else total,
                new_value=value,
            )
        return _replace_column_at(df, df.columns.get_loc("total_spent"), recovered)

    def _clean_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize headers to unique lower-case Unicode names."""
        original_names = list(df.columns)
        final_names = unique_headers(df.columns)
        changed = [
            i
            for i, (old, new) in enumerate(zip(original_names, final_names))
            if old != new
        ]
        if changed:
            df = df.set_axis(final_names, axis=1)
            self._record_action(
                action_type="clean_column_names",
                column=None,
                description=f"Cleaned {len(changed)} column names",
                rows_affected=0,
                old_value=str(original_names[:3]),
                new_value=str(final_names[:3]),
            )
        return df
