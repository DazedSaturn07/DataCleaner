"""
Optional statistical processing for the Hybrid Intelligent Dataset Cleaner:
explicit missing-value estimates and outlier flags. Nothing is removed.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest

from .parsing import is_identifier
from .utils import MODELS_DIR, get_logger, infer_column_type
from .utils import replace_column_at as _replace_column_at
from .utils import series_at as _series_at

# Columns with more missing values than this are left for review, not estimated.
MAX_IMPUTE_MISSING_PCT = 80.0


# ============================================================================
# SMART IMPUTER
# ============================================================================
class SmartImputer:
    """
    Type-aware imputation: mean/median for numeric columns (median when
    skewed), mode for categorical/boolean columns. Identifiers, free text and
    dates are never estimated.

    ``fit`` learns a strategy and a fill value per column. When it is fitted on
    clean reference data (training), those reference fill values are reused on
    dirty inputs with the same schema.
    """

    def __init__(self):
        self.logger = get_logger()
        self.strategies: Dict[str, str] = {}
        self.column_stats: Dict[str, Dict[str, Any]] = {}
        self.imputed_rows: Dict[str, List[int]] = {}

    def fit(self, df: pd.DataFrame) -> "SmartImputer":
        """Learn a strategy and fill value for every column."""
        self.logger.info("[bold cyan]Smart Imputer:[/] Fitting imputation strategies")
        self.strategies = {}
        self.column_stats = {}
        self.imputed_rows = {}
        for col_idx, col in enumerate(df.columns):
            self._fit_column(col, _series_at(df, col_idx))
        return self

    def fit_missing(self, df: pd.DataFrame) -> "SmartImputer":
        """
        Fit only columns without a strategy.

        Trained strategies loaded from disk are reused unchanged; unseen
        columns get an adaptive strategy from the incoming data.
        """
        new_cols = 0
        for col_idx, col in enumerate(df.columns):
            if col not in self.strategies:
                self._fit_column(col, _series_at(df, col_idx))
                new_cols += 1
        self.logger.info(
            f"[bold cyan]Smart Imputer:[/] Reusing {len(self.strategies) - new_cols} "
            f"trained strategies; fitted {new_cols} new column(s)"
        )
        return self

    def _fit_column(self, col: str, series: pd.Series) -> None:
        strategy = self._determine_strategy(series)
        self.strategies[col] = strategy
        fill = self._fill_value(series, strategy)
        if fill is not None:
            self.column_stats[col] = {"fill_value": fill}
        if strategy != "none":
            self.logger.debug(f"  {col}: {strategy}")

    def _determine_strategy(self, series: pd.Series) -> str:
        """Return 'mean', 'median', 'mode' or 'none' for a column."""
        non_null = series.dropna()
        if non_null.empty or is_identifier(series.name, series):
            return "none"
        inferred = infer_column_type(series)
        if inferred == "numeric":
            numeric = pd.to_numeric(non_null, errors="coerce").dropna()
            if len(numeric) < 3:
                return "median"
            skewness = stats.skew(numeric.to_numpy(dtype=float), bias=False)
            return (
                "median" if not np.isfinite(skewness) or abs(skewness) > 1 else "mean"
            )
        if inferred in {"categorical", "boolean"}:
            return "mode"
        return "none"  # free text and dates are not safely inferable

    @staticmethod
    def _fill_value(series: pd.Series, strategy: str) -> Any:
        if strategy in {"mean", "median"}:
            numeric = pd.to_numeric(series, errors="coerce").astype(float)
            value = numeric.mean() if strategy == "mean" else numeric.median()
            return None if pd.isna(value) else float(value)
        if strategy == "mode":
            mode = series.dropna().mode()
            if not mode.empty:
                value = mode.iloc[0]
                return value.item() if isinstance(value, np.generic) else value
        return None

    def transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """Fill missing cells only; existing (even invalid) values are never replaced."""
        self.logger.info("[bold cyan]Smart Imputer:[/] Applying imputation")
        result = df
        imputed_counts: Dict[str, int] = {}
        self.imputed_rows = {}

        for col_idx, col in enumerate(df.columns):
            strategy = self.strategies.get(col, "none")
            if strategy == "none":
                continue
            column = _series_at(result, col_idx)
            missing = column.isna()
            missing_count = int(missing.sum())
            if missing_count == 0:
                continue
            if missing_count / len(column) * 100 > MAX_IMPUTE_MISSING_PCT:
                self.logger.debug(f"  Skipped '{col}': too many missing values")
                continue

            fill = self.column_stats.get(col, {}).get("fill_value")
            if fill is None:
                fill = self._fill_value(column, strategy)
            if fill is None:
                continue
            if strategy in {"mean", "median"} and pd.api.types.is_integer_dtype(
                column.dtype
            ):
                fill = int(round(fill))
            try:
                filled = column.mask(missing, fill)
            except (TypeError, ValueError):
                filled = column.astype(object).mask(missing, fill)

            result = _replace_column_at(result, col_idx, filled)
            imputed_counts[col] = missing_count
            self.imputed_rows[col] = df.index[missing.to_numpy()].tolist()
            self.logger.debug(
                f"  Imputed {missing_count} values in '{col}' using {strategy}"
            )

        self.logger.info(f"  Total values imputed: {sum(imputed_counts.values())}")
        return result, imputed_counts

    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """Fit and transform in one step."""
        return self.fit(df).transform(df)


# ============================================================================
# OUTLIER DETECTOR
# ============================================================================
class OutlierDetector:
    """Flag numeric outliers with IQR, optionally confirmed by Isolation Forest."""

    def __init__(self, contamination: float = 0.05):
        self.logger = get_logger()
        self.contamination = contamination

    def detect_outliers(
        self, df: pd.DataFrame, method: str = "both"
    ) -> Dict[str, List[Any]]:
        """
        Detect outliers in numeric columns.

        Args:
            method: 'iqr', 'zscore', 'isolation_forest', 'both' (IQR flags
                confirmed by Isolation Forest when there are > 50 values) or
                'all' (union of the three methods)

        Returns:
            Column name -> list of row index labels
        """
        self.logger.info("[bold cyan]Outlier Detection:[/] Scanning for outliers")
        outliers: Dict[str, List[Any]] = {}

        for col_idx, col in enumerate(df.columns):
            series = _series_at(df, col_idx)
            if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(
                series
            ):
                continue
            values = pd.to_numeric(series, errors="coerce").astype(float).dropna()
            if len(values) < 10:
                continue

            flagged: set = set()
            if method in ("iqr", "both", "all"):
                flagged.update(self._detect_iqr_outliers(values))
            if method in ("zscore", "all"):
                flagged.update(self._detect_zscore_outliers(values))
            if method in ("isolation_forest", "both", "all") and len(values) > 50:
                forest = set(self._detect_isolation_forest_outliers(values))
                flagged = flagged & forest if method == "both" else flagged | forest

            if flagged:
                outliers[col] = list(
                    dict.fromkeys(label for label in values.index if label in flagged)
                )
                self.logger.debug(f"  {col}: {len(flagged)} outliers detected")

        total = sum(len(v) for v in outliers.values())
        self.logger.info(f"  Total outliers detected: {total}")
        return outliers

    @staticmethod
    def _detect_iqr_outliers(values: pd.Series) -> List[Any]:
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        mask = (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)
        return values.index[mask.to_numpy()].tolist()

    @staticmethod
    def _detect_zscore_outliers(values: pd.Series, threshold: float = 3.0) -> List[Any]:
        std = values.std(ddof=0)
        if not std:
            return []
        mask = ((values - values.mean()).abs() / std) > threshold
        return values.index[mask.to_numpy()].tolist()

    def _detect_isolation_forest_outliers(self, values: pd.Series) -> List[Any]:
        try:
            forest = IsolationForest(
                contamination=self.contamination, random_state=42, n_jobs=-1
            )
            predictions = forest.fit_predict(values.to_numpy().reshape(-1, 1))
            return values.index[predictions == -1].tolist()
        except ValueError as e:
            self.logger.debug(f"Isolation Forest failed: {e}")
            return []

    def flag_outliers(
        self,
        df: pd.DataFrame,
        outliers: Dict[str, List[Any]],
        flag_column: str = "_outlier_flag",
    ) -> pd.DataFrame:
        """Add a boolean flag column; no value or row is removed."""
        flagged = set().union(*outliers.values()) if outliers else set()
        result = df.copy()
        result[flag_column] = df.index.isin(list(flagged))
        self.logger.info(
            f"  Flagged {int(result[flag_column].sum())} rows as potential outliers"
        )
        return result


# ============================================================================
# CLASSICAL ML CLEANER (MAIN CLASS)
# ============================================================================
class ClassicalMLCleaner:
    """Coordinates optional imputation and outlier flagging."""

    def __init__(self, model_dir: Optional[Path] = None):
        self.logger = get_logger()
        self.model_dir = model_dir or MODELS_DIR / "classical"
        self.model_dir.mkdir(parents=True, exist_ok=True)

        self.smart_imputer = SmartImputer()
        self.outlier_detector = OutlierDetector()
        self.imputed_counts: Dict[str, int] = {}
        self.outlier_indices: Dict[str, List[Any]] = {}
        # True once trained strategies were loaded, so process() reuses them.
        self.models_loaded: bool = False

    def reset(self) -> None:
        """Forget per-file results before processing the next dataset."""
        self.imputed_counts = {}
        self.outlier_indices = {}
        self.models_loaded = False
        self.smart_imputer.imputed_rows = {}

    def process(
        self,
        df: pd.DataFrame,
        impute_missing: bool = True,
        detect_outliers: bool = True,
    ) -> pd.DataFrame:
        """Apply optional imputation and outlier flags to a copy of df."""
        self.logger.info("[bold green]Classical ML:[/] Starting ML-based processing")
        result = df.copy()

        if impute_missing:
            if self.models_loaded and self.smart_imputer.strategies:
                self.smart_imputer.fit_missing(result)
                result, self.imputed_counts = self.smart_imputer.transform(result)
            else:
                result, self.imputed_counts = self.smart_imputer.fit_transform(result)

        if detect_outliers:
            self.outlier_indices = self.outlier_detector.detect_outliers(result)
            if self.outlier_indices:
                result = self.outlier_detector.flag_outliers(
                    result, self.outlier_indices
                )
        return result

    def save_models(self, filename: str = "classical_state.pkl") -> Path:
        """Save learned imputation strategies and reference fill values."""
        state = {
            "strategies": self.smart_imputer.strategies,
            "column_stats": self.smart_imputer.column_stats,
        }
        model_path = self.model_dir / filename
        joblib.dump(state, model_path)
        self.logger.info(f"Saved classical ML state to {model_path}")
        return model_path

    def load_models(self, filename: str = "classical_state.pkl") -> bool:
        """Load trained state; returns False when no matching file exists."""
        self.models_loaded = False
        self.smart_imputer.strategies = {}
        self.smart_imputer.column_stats = {}
        model_path = self.model_dir / filename
        if not model_path.exists():
            return False
        state = joblib.load(model_path)
        self.smart_imputer.strategies = dict(state.get("strategies", {}))
        self.smart_imputer.column_stats = dict(state.get("column_stats", {}))
        self.models_loaded = bool(self.smart_imputer.strategies)
        self.logger.info(f"Loaded classical ML state from {model_path}")
        return True
