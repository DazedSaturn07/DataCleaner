"""
Classical Machine Learning module for the Hybrid Intelligent Dataset Cleaner.
Provides ML-based decision support for data cleaning operations.
"""

from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from scipy import stats
import joblib

from .utils import get_logger, infer_column_type, MODELS_DIR


def _series_at(df: pd.DataFrame, col_idx: int) -> pd.Series:
    """Return a Series by position, including when labels are duplicated."""
    return next(iter(df.take([col_idx], axis=1).items()))[1]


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
# COLUMN IMPORTANCE SCORER
# ============================================================================
class ColumnImportanceScorer:
    """
    Scores column importance using various ML techniques.
    Helps determine which columns are valuable and shouldn't be dropped.
    """

    def __init__(self):
        self.logger = get_logger()
        self.importance_scores: Dict[str, float] = {}

    def score_columns(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Score each column's importance based on multiple factors.

        Args:
            df: DataFrame to analyze

        Returns:
            Dictionary mapping column names to importance scores (0-100)
        """
        self.logger.info("[bold cyan]Column Importance:[/] Scoring columns")

        scores = {}

        for col in df.columns:
            score = self._score_single_column(df, col)
            scores[col] = score

        self.importance_scores = scores

        # Log results
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        self.logger.debug("Column importance ranking:")
        for col, score in sorted_scores[:5]:
            self.logger.debug(f"  {col}: {score:.1f}")

        return scores

    def _score_single_column(self, df: pd.DataFrame, col: str) -> float:
        """
        Calculate importance score for a single column.

        Args:
            df: Full DataFrame
            col: Column name to score

        Returns:
            Importance score (0-100)
        """
        series = df[col]
        score = 50.0  # Start at baseline

        # Factor 1: Completeness (0-25 points)
        completeness = 1 - (series.isna().sum() / len(series))
        score += completeness * 25

        # Factor 2: Uniqueness/Information content (0-15 points)
        unique_ratio = (
            series.nunique() / len(series.dropna()) if len(series.dropna()) > 0 else 0
        )

        if unique_ratio == 1:  # Likely ID column
            score += 15
        elif 0.5 < unique_ratio < 1:  # High info
            score += 12
        elif 0.1 < unique_ratio <= 0.5:  # Good info
            score += 8
        elif unique_ratio > 0:
            score += 3

        # Factor 3: Non-constant (0-10 points)
        if series.nunique() > 1:
            score += 10
        else:
            score -= 20  # Penalize constant columns

        # Factor 4: Data type appropriateness (0-5 points)
        inferred = infer_column_type(series)
        if inferred != "empty":
            score += 5

        # Normalize to 0-100
        return max(0, min(100, score))

    def get_low_importance_columns(self, threshold: float = 30.0) -> List[str]:
        """
        Get columns that have low importance scores.

        Args:
            threshold: Score threshold below which columns are considered low importance

        Returns:
            List of low importance column names
        """
        return [
            col for col, score in self.importance_scores.items() if score < threshold
        ]


# ============================================================================
# SMART IMPUTER
# ============================================================================
class SmartImputer:
    """
    Intelligent imputation that selects strategy based on data characteristics.
    Uses median for numeric (default) and mode for categorical per requirements.
    """

    def __init__(self):
        self.logger = get_logger()
        self.strategies: Dict[str, str] = {}
        self.imputers: Dict[str, SimpleImputer] = {}
        self.column_stats: Dict[str, Dict[str, Any]] = {}
        self.imputed_rows: Dict[
            str, List[int]
        ] = {}  # Track which rows were imputed per column

    def fit(self, df: pd.DataFrame):
        """
        Analyze data and determine optimal imputation strategy for each column.

        Args:
            df: DataFrame to fit on
        """
        self.logger.info("[bold cyan]Smart Imputer:[/] Fitting imputation strategies")
        self.strategies = {}
        self.imputers = {}
        self.column_stats = {}
        self.imputed_rows = {}

        for col_idx, col in enumerate(df.columns):
            series = df.iloc[:, col_idx]
            strategy = self._determine_strategy(series)
            self.strategies[col] = strategy

            if strategy != "none":
                self.logger.debug(f"  {col}: {strategy}")

        return self

    def _determine_strategy(self, series: pd.Series) -> str:
        """
        Determine the best imputation strategy for a column.

        Args:
            series: Column to analyze

        Returns:
            Strategy string: 'mean', 'median', 'mode', 'none'
        """
        # Check if imputation is needed
        missing_pct = series.isna().sum() / len(series) * 100

        if missing_pct == 0:
            return "none"

        if missing_pct > 80:
            # Too much missing - flag for review
            return "none"

        from .parsing import is_identifier

        if is_identifier(series.name, series):
            return "none"
        inferred_type = infer_column_type(series)

        if inferred_type == "numeric":
            # For numeric, choose between mean and median based on skewness
            non_null = pd.Series(
                pd.to_numeric(series.dropna(), errors="coerce")
            ).dropna()

            if len(non_null) > 0:
                skewness = abs(
                    float(stats.skew(non_null.to_numpy(dtype=float), bias=False))
                )

                # If highly skewed, use median
                if skewness > 1:
                    return "median"
                else:
                    return "mean"
            return "median"

        elif inferred_type in {"categorical", "boolean"}:
            return "mode"

        elif inferred_type == "datetime":
            return "none"

        else:
            return "none"  # Free text is not safely inferable

    def transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """
        Apply imputation to missing values.

        Args:
            df: DataFrame to transform

        Returns:
            Tuple of (transformed DataFrame, dict of imputed counts per column)
        """
        self.logger.info("[bold cyan]Smart Imputer:[/] Applying imputation")

        result = df.copy()
        imputed_counts: Dict[str, int] = {}
        self.imputed_rows = {}  # Reset tracking

        for col_idx, col in enumerate(df.columns):
            strategy = self.strategies.get(col, "none")

            if strategy == "none":
                continue

            column_data = _series_at(result, col_idx)

            # Track which rows are missing BEFORE imputation
            missing_mask = column_data.isna()
            missing_before = int(missing_mask.sum())

            if missing_before == 0:
                continue

            # Store row indices that will be imputed
            imputed_row_indices = result.index[missing_mask].tolist()

            try:
                if strategy == "mean":
                    numeric_values = pd.to_numeric(column_data, errors="coerce").astype(
                        float
                    )
                    numeric_series: pd.Series = pd.Series(
                        numeric_values, index=column_data.index
                    )
                    fill_value = numeric_series.mean()
                    filled = numeric_series.fillna(fill_value)
                    if pd.api.types.is_integer_dtype(column_data.dtype):
                        filled = filled.round().astype("Int64")
                    result = _replace_column_at(result, col_idx, filled)

                elif strategy == "median":
                    numeric_values = pd.to_numeric(column_data, errors="coerce").astype(
                        float
                    )
                    numeric_series: pd.Series = pd.Series(
                        numeric_values, index=column_data.index
                    )
                    fill_value = numeric_series.median()
                    filled = numeric_series.fillna(fill_value)
                    if pd.api.types.is_integer_dtype(column_data.dtype):
                        filled = filled.round().astype("Int64")
                    result = _replace_column_at(result, col_idx, filled)

                elif strategy == "mode":
                    mode_value = column_data.mode()
                    if len(mode_value) > 0:
                        result = _replace_column_at(
                            result, col_idx, column_data.fillna(mode_value.iloc[0])
                        )

                elif strategy == "ffill":
                    result = _replace_column_at(
                        result, col_idx, column_data.ffill().bfill()
                    )

                elif strategy == "bfill":
                    result = _replace_column_at(
                        result, col_idx, column_data.bfill().ffill()
                    )

                updated_column = _series_at(result, col_idx)
                missing_after = int(updated_column.isna().sum())
                imputed = int(missing_before - missing_after)

                if imputed > 0:
                    imputed_counts[col] = imputed
                    self.imputed_rows[col] = imputed_row_indices[
                        :imputed
                    ]  # Only rows actually imputed
                    self.logger.debug(
                        f"  Imputed {imputed} values in '{col}' using {strategy}"
                    )

            except Exception as e:
                self.logger.warning(f"Could not impute '{col}': {e}")

        total_imputed = sum(imputed_counts.values())
        self.logger.info(f"  Total values imputed: {total_imputed}")

        return result, imputed_counts

    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """Fit and transform in one step."""
        self.fit(df)
        return self.transform(df)

    def fit_missing(self, df: pd.DataFrame) -> "SmartImputer":
        """
        Determine strategies ONLY for columns that don't already have one.

        Used when trained strategies were loaded from disk: pre-trained columns
        keep their loaded strategy (true reuse), while new/unseen columns get an
        adaptive strategy so cleaning still works on novel schemas.
        """
        new_cols = 0
        for col_idx, col in enumerate(df.columns):
            if col in self.strategies:
                continue
            series = df.iloc[:, col_idx]
            self.strategies[col] = self._determine_strategy(series)
            new_cols += 1
        if new_cols:
            self.logger.info(
                f"[bold cyan]Smart Imputer:[/] Reusing {len(self.strategies) - new_cols} "
                f"trained strategies; fitted {new_cols} new column(s)"
            )
        else:
            self.logger.info(
                f"[bold cyan]Smart Imputer:[/] Reusing {len(self.strategies)} trained strategies"
            )
        return self


# ============================================================================
# OUTLIER DETECTOR
# ============================================================================
class OutlierDetector:
    """
    Detect outliers using statistical methods and Isolation Forest.
    """

    def __init__(self, contamination: float = 0.05):
        """
        Initialize outlier detector.

        Args:
            contamination: Expected proportion of outliers (0-0.5)
        """
        self.logger = get_logger()
        self.contamination = contamination
        self.isolation_forest: Optional[IsolationForest] = None
        self.scalers: Dict[str, StandardScaler] = {}
        self.outlier_masks: Dict[str, np.ndarray] = {}

    def detect_outliers(
        self, df: pd.DataFrame, method: str = "both"
    ) -> Dict[str, List[int]]:
        """
        Detect outliers in numeric columns.

        Args:
            df: DataFrame to analyze
            method: Detection method ('iqr', 'zscore', 'isolation_forest', 'both', 'all')
                    'both' = IQR + Isolation Forest intersection
                    'all' = IQR + Z-score + Isolation Forest

        Returns:
            Dictionary mapping column names to lists of outlier indices
        """
        self.logger.info("[bold cyan]Outlier Detection:[/] Scanning for outliers")

        outliers: Dict[str, List[int]] = {}

        for col_idx, col in enumerate(df.columns):
            series = df.iloc[:, col_idx]
            if not pd.api.types.is_numeric_dtype(series):
                continue

            col_outliers: set[int] = set()
            series = series.dropna()

            if len(series) < 10:
                continue

            # IQR method
            if method in ("iqr", "both", "all"):
                iqr_outliers = self._detect_iqr_outliers(series)
                col_outliers.update(iqr_outliers)

            # Z-score method
            if method in ("zscore", "all"):
                zscore_outliers = self._detect_zscore_outliers(series)
                col_outliers.update(zscore_outliers)

            # Isolation Forest
            if method in ("isolation_forest", "both", "all") and len(series) > 50:
                if_outliers = self._detect_isolation_forest_outliers(series)

                if method == "both":
                    # Intersection - only flag if both methods agree
                    col_outliers = col_outliers.intersection(set(if_outliers))
                else:
                    col_outliers.update(if_outliers)

            if col_outliers:
                outliers[col] = list(col_outliers)
                self.logger.debug(f"  {col}: {len(col_outliers)} outliers detected")

        total_outliers = sum(len(v) for v in outliers.values())
        self.logger.info(f"  Total outliers detected: {total_outliers}")

        return outliers

    def _detect_iqr_outliers(self, series: pd.Series) -> List[int]:
        """Detect outliers using IQR method."""
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_mask = (series < lower_bound) | (series > upper_bound)
        return series[outlier_mask].index.tolist()

    def _detect_zscore_outliers(
        self, series: pd.Series, threshold: float = 3.0
    ) -> List[int]:
        """
        Detect outliers using Z-score method.

        Args:
            series: Numeric series to analyze
            threshold: Z-score threshold (default 3.0 = 3 standard deviations)

        Returns:
            List of outlier indices
        """
        try:
            z_scores = np.abs(stats.zscore(series, nan_policy="omit"))
            outlier_mask = z_scores > threshold
            return series[outlier_mask].index.tolist()
        except Exception:
            return []

    def _detect_isolation_forest_outliers(self, series: pd.Series) -> List[int]:
        """Detect outliers using Isolation Forest."""
        try:
            X = series.values.reshape(-1, 1)

            iso_forest = IsolationForest(
                contamination=self.contamination, random_state=42, n_jobs=-1
            )

            predictions = iso_forest.fit_predict(X)
            outlier_mask = predictions == -1

            return series.index[outlier_mask].tolist()

        except Exception as e:
            self.logger.debug(f"Isolation Forest failed: {e}")
            return []

    def flag_outliers(
        self,
        df: pd.DataFrame,
        outliers: Dict[str, List[int]],
        flag_column: str = "_outlier_flag",
    ) -> pd.DataFrame:
        """
        Add outlier flags to DataFrame without removing data.

        Args:
            df: DataFrame to modify
            outliers: Dictionary of outlier indices per column
            flag_column: Name of flag column to add

        Returns:
            DataFrame with outlier flag column
        """
        result = df.copy()

        # Create flag column
        result[flag_column] = False

        for col, indices in outliers.items():
            valid_indices = [i for i in indices if i in result.index]
            result.loc[valid_indices, flag_column] = True

        flagged_count = result[flag_column].sum()
        self.logger.info(f"  Flagged {flagged_count} rows as potential outliers")

        return result


# ============================================================================
# CLASSICAL ML CLEANER (MAIN CLASS)
# ============================================================================
class ClassicalMLCleaner:
    """
    Main class that orchestrates all classical ML-based cleaning operations.
    """

    def __init__(self, model_dir: Optional[Path] = None):
        """
        Initialize the classical ML cleaner.

        Args:
            model_dir: Directory for saving/loading models
        """
        self.logger = get_logger()
        self.model_dir = model_dir or MODELS_DIR / "classical"
        self.model_dir.mkdir(parents=True, exist_ok=True)

        self.importance_scorer = ColumnImportanceScorer()
        self.smart_imputer = SmartImputer()
        self.outlier_detector = OutlierDetector()

        self.column_scores: Dict[str, float] = {}
        self.imputed_counts: Dict[str, int] = {}
        self.outlier_indices: Dict[str, List[int]] = {}

        # True once trained strategies have been loaded from disk, so process()
        # reuses them (transform) instead of refitting on the dirty input.
        self.models_loaded: bool = False

    def process(
        self,
        df: pd.DataFrame,
        score_columns: bool = True,
        impute_missing: bool = True,
        detect_outliers: bool = True,
    ) -> pd.DataFrame:
        """
        Apply all classical ML processing to the DataFrame.

        Args:
            df: DataFrame to process
            score_columns: Whether to score column importance
            impute_missing: Whether to impute missing values
            detect_outliers: Whether to detect and flag outliers

        Returns:
            Processed DataFrame
        """
        self.logger.info("[bold green]Classical ML:[/] Starting ML-based processing")

        result = df.copy()

        # Score columns
        if score_columns:
            self.column_scores = self.importance_scorer.score_columns(result)

        # Impute missing values
        if impute_missing:
            if self.models_loaded and self.smart_imputer.strategies:
                # True reuse: apply trained strategies, only fitting unseen columns.
                self.smart_imputer.fit_missing(result)
                result, self.imputed_counts = self.smart_imputer.transform(result)
            else:
                # Adaptive imputation: no trained model available for this schema.
                result, self.imputed_counts = self.smart_imputer.fit_transform(result)

        # Detect outliers
        if detect_outliers:
            self.outlier_indices = self.outlier_detector.detect_outliers(result)
            # Flag but don't remove outliers
            if self.outlier_indices:
                result = self.outlier_detector.flag_outliers(
                    result, self.outlier_indices
                )

        return result

    def get_low_value_columns(self, threshold: float = 30.0) -> List[str]:
        """Get columns with low importance scores."""
        return self.importance_scorer.get_low_importance_columns(threshold)

    def save_models(self, filename: str = "classical_state.pkl"):
        """Save trained models to disk."""
        state = {
            "strategies": self.smart_imputer.strategies,
            "column_stats": self.smart_imputer.column_stats,
        }

        model_path = self.model_dir / filename
        joblib.dump(state, model_path)
        self.logger.info(f"Saved classical ML state to {model_path}")

    def load_models(self, filename: str = "classical_state.pkl") -> bool:
        """Load trained models from disk."""
        self.models_loaded = False
        self.smart_imputer.strategies = {}
        self.smart_imputer.column_stats = {}
        model_path = self.model_dir / filename

        if model_path.exists():
            state = joblib.load(model_path)
            self.smart_imputer.strategies = state.get("strategies", {})
            self.smart_imputer.column_stats = state.get("column_stats", {})
            self.models_loaded = bool(self.smart_imputer.strategies)
            self.logger.info("Loaded classical ML state")
            return True

        return False


def process_with_ml(
    df: pd.DataFrame,
    score_columns: bool = True,
    impute_missing: bool = True,
    detect_outliers: bool = True,
) -> pd.DataFrame:
    """
    Convenience function to apply classical ML processing.

    Args:
        df: DataFrame to process
        score_columns: Score column importance
        impute_missing: Impute missing values
        detect_outliers: Detect outliers

    Returns:
        Processed DataFrame
    """
    cleaner = ClassicalMLCleaner()
    return cleaner.process(df, score_columns, impute_missing, detect_outliers)
