"""
Rule Engine for the Hybrid Intelligent Dataset Cleaner.
Provides deterministic, rule-based cleaning operations.
"""

import re
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

from .utils import get_logger, infer_column_type


def _series_at(df: pd.DataFrame, col_idx: int) -> pd.Series:
    """Return the Series at a column position, even when labels are duplicated."""
    return next(iter(df.take([col_idx], axis=1).items()))[1]

# ============================================================================
# DATA CLASSES
# ============================================================================
@dataclass
class CleaningAction:
    """Record of a single cleaning action."""
    action_type: str
    column: Optional[str]
    description: str
    rows_affected: int
    before_sample: Optional[Any] = None
    after_sample: Optional[Any] = None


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
        self.strip_whitespace = self.config.get('strip_whitespace', True)
        self.remove_duplicates = self.config.get('remove_duplicates', True)
        self.normalize_case = self.config.get('normalize_case', False)
        self.fix_empty_strings = self.config.get('fix_empty_strings', True)
        self.standardize_dates = self.config.get('standardize_dates', True)
        self.remove_empty_rows = self.config.get('remove_empty_rows', True)
        self.remove_empty_cols = self.config.get('remove_empty_cols', True)
        self.duplicate_keep = self.config.get('duplicate_keep', 'first')

    def clean(self, df: pd.DataFrame) -> RuleEngineResult:
        """
        Apply all rule-based cleaning operations.
        Includes operations from Power BI, Excel, and Tableau.

        Args:
            df: DataFrame to clean

        Returns:
            RuleEngineResult with cleaned data and actions
        """
        self.logger.info("[bold cyan]Rule Engine:[/] Starting rule-based cleaning")
        self.actions = []

        rows_before = len(df)
        cols_before = len(df.columns)

        # Create a copy to avoid modifying original
        cleaned = df.copy()

        # ============================================================
        # PHASE 1: STRUCTURAL CLEANING
        # ============================================================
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
        cleaned = self._clean_non_printable(cleaned)

        # Remove extra spaces (multiple spaces to single)
        cleaned = self._normalize_spaces(cleaned)

        if self.fix_empty_strings:
            cleaned = self._fix_empty_strings(cleaned)

        # Standardize null representations (NA, N/A, NULL, None, -, etc.)
        cleaned = self._standardize_nulls(cleaned)

        # ============================================================
        # PHASE 3: VALUE STANDARDIZATION (Tableau Prep/Power BI)
        # ============================================================
        # Standardize case for categorical columns
        cleaned = self._standardize_case(cleaned)

        # Clean currency and number formatting
        cleaned = self._clean_currency_symbols(cleaned)

        # Clean percentage values
        cleaned = self._clean_percentages(cleaned)

        # ============================================================
        # PHASE 4: DUPLICATE REMOVAL
        # ============================================================
        if self.remove_duplicates:
            cleaned = self._remove_duplicates(cleaned)

        # ============================================================
        # PHASE 5: DATE AND TYPE STANDARDIZATION
        # ============================================================
        if self.standardize_dates:
            cleaned = self._standardize_dates(cleaned)

        # Always apply type coercion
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
            columns_after=len(cleaned.columns)
        )

        self.logger.info(f"  Applied {len(self.actions)} cleaning rules")
        self.logger.info(f"  Rows: {rows_before:,} → {result.rows_after:,}")
        self.logger.info(f"  Columns: {cols_before} → {result.columns_after}")

        return result

    def _record_action(
        self,
        action_type: str,
        column: Optional[str],
        description: str,
        rows_affected: int,
        before_sample: Optional[Any] = None,
        after_sample: Optional[Any] = None
    ):
        """Record a cleaning action."""
        action = CleaningAction(
            action_type=action_type,
            column=column,
            description=description,
            rows_affected=rows_affected,
            before_sample=before_sample,
            after_sample=after_sample
        )
        self.actions.append(action)
        self.logger.debug(f"  Action: {description}")

    def _remove_empty_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove rows that are completely empty."""
        empty_mask = df.isna().all(axis=1)
        empty_count = empty_mask.sum()

        if empty_count > 0:
            df = df[~empty_mask].reset_index(drop=True)
            self._record_action(
                action_type="remove_rows",
                column=None,
                description=f"Removed {empty_count} completely empty rows",
                rows_affected=empty_count
            )

        return df

    def _remove_empty_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove columns that are completely empty."""
        empty_cols = df.columns[df.isna().all()].tolist()

        if empty_cols:
            df = df.drop(columns=empty_cols)
            self._record_action(
                action_type="remove_columns",
                column=None,
                description=f"Removed {len(empty_cols)} empty columns: {empty_cols}",
                rows_affected=0
            )

        return df

    def _strip_whitespace(self, df: pd.DataFrame) -> pd.DataFrame:
        """Strip leading/trailing whitespace from string columns."""
        total_affected = 0
        object_column_indices = [idx for idx, dtype in enumerate(df.dtypes.astype(str).tolist()) if dtype == 'object']

        for col_idx in object_column_indices:
            col = df.columns[col_idx]
            series = _series_at(df, col_idx)
            # Count cells with whitespace issues
            original = series.astype(str)
            stripped = original.str.strip()
            affected = (original != stripped) & series.notna()
            affected_count = int(affected.sum())

            if affected_count > 0:
                before_sample = series.loc[affected].head(1).values[0] if affected.any() else None
                df.iloc[:, col_idx] = series.apply(
                    lambda x: x.strip() if isinstance(x, str) else x
                )
                updated_series = _series_at(df, col_idx)
                after_sample = updated_series.loc[affected].head(1).values[0] if affected.any() else None

                total_affected += affected_count
                self._record_action(
                    action_type="strip_whitespace",
                    column=col,
                    description=f"Stripped whitespace from {affected_count} values in '{col}'",
                    rows_affected=affected_count,
                    before_sample=repr(before_sample) if before_sample else None,
                    after_sample=repr(after_sample) if after_sample else None
                )

        return df

    def _fix_empty_strings(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replace empty strings with NaN."""
        total_affected = 0
        object_column_indices = [idx for idx, dtype in enumerate(df.dtypes.astype(str).tolist()) if dtype == 'object']

        for col_idx in object_column_indices:
            col = df.columns[col_idx]
            series = _series_at(df, col_idx)
            empty_mask = series.astype(str).str.strip() == ''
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
                    before_sample="''",
                    after_sample="NaN"
                )

        return df

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate rows."""
        duplicate_count = df.duplicated(keep=self.duplicate_keep).sum()

        if duplicate_count > 0:
            df = df.drop_duplicates(keep=self.duplicate_keep).reset_index(drop=True)
            self._record_action(
                action_type="remove_duplicates",
                column=None,
                description=f"Removed {duplicate_count} duplicate rows (keeping {self.duplicate_keep})",
                rows_affected=duplicate_count
            )

        return df

    def _standardize_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Attempt to standardize date columns."""
        for col_idx, col in enumerate(df.columns):
            series = _series_at(df, col_idx)
            if infer_column_type(series) == 'datetime':
                try:
                    # Try to parse dates
                    original_non_null = pd.Series(series.dropna(), copy=False)

                    if len(original_non_null) > 0:
                        parsed = pd.Series(pd.to_datetime(series, errors='coerce'), index=series.index)

                        # Check if parsing was successful
                        null_before = int(series.isna().sum())
                        null_after = int(parsed.isna().sum())

                        # Only apply if we didn't lose too many values
                        if null_after <= null_before + len(original_non_null) * 0.1:
                            before_sample = str(original_non_null.iloc[0]) if len(original_non_null) > 0 else None
                            df.iloc[:, col_idx] = parsed
                            updated_series = _series_at(df, col_idx)
                            after_sample = str(updated_series.dropna().iloc[0]) if updated_series.notna().any() else None

                            self._record_action(
                                action_type="standardize_dates",
                                column=col,
                                description=f"Standardized date format in '{col}'",
                                rows_affected=len(original_non_null),
                                before_sample=before_sample,
                                after_sample=after_sample
                            )
                except Exception as e:
                    self.logger.debug(f"Could not standardize dates in '{col}': {e}")

        return df

    def _coerce_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Attempt to coerce columns to appropriate types."""
        for col_idx, col in enumerate(df.columns):
            series = _series_at(df, col_idx)
            inferred = infer_column_type(series)
            current_dtype = str(series.dtype)

            if inferred == 'numeric' and 'object' in current_dtype:
                try:
                    # Try to convert to numeric
                    cleaned = series.astype(str).str.replace(',', '').str.strip()
                    numeric = pd.Series(pd.to_numeric(cleaned, errors='coerce'), index=df.index)

                    # Check success rate
                    original_valid = int(series.notna().sum())
                    new_valid = int(numeric.notna().sum())

                    if new_valid >= original_valid * 0.9:  # At least 90% success
                        before_sample = str(series.dropna().iloc[0]) if series.notna().any() else None
                        df.iloc[:, col_idx] = numeric
                        updated_series = _series_at(df, col_idx)
                        after_sample = str(updated_series.dropna().iloc[0]) if updated_series.notna().any() else None

                        self._record_action(
                            action_type="coerce_numeric",
                            column=col,
                            description=f"Converted '{col}' from text to numeric",
                            rows_affected=new_valid,
                            before_sample=before_sample,
                            after_sample=after_sample
                        )
                except Exception as e:
                    self.logger.debug(f"Could not coerce '{col}' to numeric: {e}")

            elif inferred == 'boolean' and 'object' in current_dtype:
                try:
                    # Map boolean-like strings
                    bool_map = {
                        'true': True, 'false': False,
                        'yes': True, 'no': False,
                        '1': True, '0': False,
                        't': True, 'f': False,
                        'y': True, 'n': False
                    }

                    mapped = df[col].astype(str).str.lower().str.strip().map(bool_map)

                    if mapped.notna().sum() >= df[col].notna().sum() * 0.9:
                        df[col] = mapped
                        self._record_action(
                            action_type="coerce_boolean",
                            column=col,
                            description=f"Converted '{col}' to boolean type",
                            rows_affected=mapped.notna().sum()
                        )
                except Exception as e:
                    self.logger.debug(f"Could not coerce '{col}' to boolean: {e}")

        return df

    def _clean_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and standardize column names."""
        original_names = list(df.columns)

        def clean_name(name: str) -> str:
            # Convert to string
            name = str(name)
            # Strip whitespace
            name = name.strip()
            # Replace spaces and special chars with underscores
            name = re.sub(r'[\s.-]+', '_', name)
            # Remove other special characters
            name = re.sub(r'[^\w]', '', name)
            # Convert to lowercase
            name = name.lower()
            # Remove leading/trailing underscores
            name = name.strip('_')
            return name if name else 'column'

        new_names = [clean_name(col) for col in df.columns]

        # Handle duplicates by adding suffix
        seen = {}
        final_names = []
        for name in new_names:
            if name in seen:
                seen[name] += 1
                final_names.append(f"{name}_{seen[name]}")
            else:
                seen[name] = 0
                final_names.append(name)

        # Check if any names changed
        changed = [i for i, (old, new) in enumerate(zip(original_names, final_names)) if old != new]

        if changed:
            df.columns = final_names
            self._record_action(
                action_type="clean_column_names",
                column=None,
                description=f"Cleaned {len(changed)} column names",
                rows_affected=0,
                before_sample=original_names[:3] if len(original_names) >= 3 else original_names,
                after_sample=final_names[:3] if len(final_names) >= 3 else final_names
            )

        return df

    # ========================================================================
    # NEW METHODS: Power BI / Excel / Tableau Operations
    # ========================================================================

    def _clean_non_printable(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove non-printable characters (Excel CLEAN function equivalent)."""
        total_affected = 0
        object_column_indices = [idx for idx, dtype in enumerate(df.dtypes.astype(str).tolist()) if dtype == 'object']

        for col_idx in object_column_indices:
            col = df.columns[col_idx]
            series = _series_at(df, col_idx)
            # Pattern for non-printable characters (ASCII 0-31 except tab/newline)
            pattern = r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]'

            mask = series.astype(str).str.contains(pattern, regex=True, na=False)
            affected_count = int(mask.sum())

            if affected_count > 0:
                df.iloc[:, col_idx] = series.apply(
                    lambda x: re.sub(pattern, '', str(x)) if pd.notna(x) else x
                )
                total_affected += affected_count
                self._record_action(
                    action_type="clean_non_printable",
                    column=col,
                    description=f"Removed non-printable characters from {affected_count} values in '{col}'",
                    rows_affected=affected_count
                )

        return df

    def _normalize_spaces(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize multiple spaces to single space (Power BI Text.Clean equivalent)."""
        total_affected = 0
        object_column_indices = [idx for idx, dtype in enumerate(df.dtypes.astype(str).tolist()) if dtype == 'object']

        for col_idx in object_column_indices:
            col = df.columns[col_idx]
            series = _series_at(df, col_idx)
            original = series.astype(str)
            # Replace multiple spaces with single space
            normalized = original.str.replace(r'\s+', ' ', regex=True)

            mask = (original != normalized) & series.notna()
            affected_count = int(mask.sum())

            if affected_count > 0:
                df.iloc[:, col_idx] = series.apply(
                    lambda x: re.sub(r'\s+', ' ', str(x)) if pd.notna(x) and isinstance(x, str) else x
                )
                total_affected += affected_count
                self._record_action(
                    action_type="normalize_spaces",
                    column=col,
                    description=f"Normalized multiple spaces to single space in {affected_count} values in '{col}'",
                    rows_affected=affected_count
                )

        return df

    def _standardize_nulls(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize various null representations to proper NaN."""
        null_patterns = [
            'na', 'n/a', 'n.a.', 'null', 'none', 'nil', '-', '--', '---',
            'nan', 'missing', 'undefined', 'not available', 'not applicable',
            '#n/a', '#na', '#null', '?', '.', '...'
        ]

        total_affected = 0

        for col in df.select_dtypes(include=['object']).columns:
            mask = df[col].astype(str).str.lower().str.strip().isin(null_patterns)
            affected_count = mask.sum()

            if affected_count > 0:
                df.loc[mask, col] = np.nan
                total_affected += affected_count
                self._record_action(
                    action_type="standardize_nulls",
                    column=col,
                    description=f"Converted {affected_count} null-like values (NA, N/A, NULL, etc.) to proper null in '{col}'",
                    rows_affected=affected_count
                )

        return df

    def _standardize_case(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize case for categorical columns (Title Case for names, etc.)."""
        for col in df.select_dtypes(include=['object']).columns:
            non_null = df[col].dropna()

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
                        variations = [v for v in unique_values.unique() if str(v).lower() == lower_val]
                        # Pick the one with highest count
                        best = max(variations, key=lambda x: value_counts.get(x, 0))
                        for var in variations:
                            case_map[var] = best

                # Count actual changes
                changes = sum(1 for val in df[col].dropna() if str(val) in case_map and str(val) != case_map.get(str(val)))

                if changes > 0:
                    df[col] = df[col].apply(lambda x: case_map.get(str(x), x) if pd.notna(x) else x)
                    self._record_action(
                        action_type="standardize_case",
                        column=col,
                        description=f"Standardized case inconsistencies in {changes} values in '{col}'",
                        rows_affected=changes
                    )

        return df

    def _clean_currency_symbols(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove currency symbols from numeric columns ($, €, £, ¥, etc.)."""
        currency_pattern = r'^[\$€£¥₹₽₩฿]\s*'
        trailing_pattern = r'\s*[\$€£¥₹₽₩฿]$'

        for col in df.select_dtypes(include=['object']).columns:
            non_null = df[col].dropna().astype(str)

            # Check if column contains currency symbols
            has_currency = non_null.str.contains(currency_pattern, regex=True, na=False).any()
            has_trailing = non_null.str.contains(trailing_pattern, regex=True, na=False).any()

            if has_currency or has_trailing:
                affected_count = non_null.str.contains(currency_pattern + '|' + trailing_pattern, regex=True, na=False).sum()

                if affected_count > 0:
                    # Remove currency symbols
                    df[col] = df[col].apply(
                        lambda x: re.sub(currency_pattern, '', re.sub(trailing_pattern, '', str(x))).strip()
                        if pd.notna(x) else x
                    )
                    self._record_action(
                        action_type="clean_currency",
                        column=col,
                        description=f"Removed currency symbols from {affected_count} values in '{col}'",
                        rows_affected=affected_count
                    )

        return df

    def _clean_percentages(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert percentage strings to decimal values (e.g., '50%' -> 0.5)."""
        percentage_pattern = r'^([\d,\.]+)\s*%$'

        for col in df.select_dtypes(include=['object']).columns:
            non_null = df[col].dropna().astype(str)

            # Check if column contains percentage values
            matches = non_null.str.match(percentage_pattern, na=False)
            affected_count = matches.sum()

            if affected_count > len(non_null) * 0.5:  # At least 50% are percentages
                def convert_pct(x):
                    if pd.isna(x):
                        return x
                    match = re.match(percentage_pattern, str(x).strip())
                    if match:
                        try:
                            return float(match.group(1).replace(',', '')) / 100
                        except Exception:
                            return x
                    return x

                df[col] = df[col].apply(convert_pct)
                self._record_action(
                    action_type="clean_percentages",
                    column=col,
                    description=f"Converted {affected_count} percentage values to decimals in '{col}' (e.g., 50% → 0.5)",
                    rows_affected=affected_count
                )

        return df


def apply_rules(
    df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None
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
