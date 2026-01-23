"""
Classical Machine Learning module for the Hybrid Intelligent Dataset Cleaner.
Provides ML-based decision support for data cleaning operations.
"""

import os
import pickle
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from scipy import stats
import joblib

from .utils import get_logger, infer_column_type, MODELS_DIR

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
        unique_ratio = series.nunique() / len(series.dropna()) if len(series.dropna()) > 0 else 0
        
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
        if inferred != 'empty':
            score += 5
        
        # Normalize to 0-100
        return max(0, min(100, score))
    
    def get_low_importance_columns(
        self, 
        threshold: float = 30.0
    ) -> List[str]:
        """
        Get columns that have low importance scores.
        
        Args:
            threshold: Score threshold below which columns are considered low importance
            
        Returns:
            List of low importance column names
        """
        return [col for col, score in self.importance_scores.items() if score < threshold]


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
        self.imputed_rows: Dict[str, List[int]] = {}  # Track which rows were imputed per column
    
    def fit(self, df: pd.DataFrame):
        """
        Analyze data and determine optimal imputation strategy for each column.
        
        Args:
            df: DataFrame to fit on
        """
        self.logger.info("[bold cyan]Smart Imputer:[/] Fitting imputation strategies")
        
        for col in df.columns:
            strategy = self._determine_strategy(df[col])
            self.strategies[col] = strategy
            
            if strategy != 'none':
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
            return 'none'
        
        if missing_pct > 80:
            # Too much missing - flag for review
            return 'none'
        
        inferred_type = infer_column_type(series)
        
        if inferred_type == 'numeric':
            # For numeric, choose between mean and median based on skewness
            non_null = pd.to_numeric(series.dropna(), errors='coerce').dropna()
            
            if len(non_null) > 0:
                skewness = abs(non_null.skew())
                
                # If highly skewed, use median
                if skewness > 1:
                    return 'median'
                else:
                    return 'mean'
            return 'median'
        
        elif inferred_type in {'categorical', 'boolean'}:
            return 'mode'
        
        elif inferred_type == 'datetime':
            return 'none'  # Don't impute dates by default
        
        else:
            return 'mode'  # Default for text
    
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
        imputed_counts = {}
        self.imputed_rows = {}  # Reset tracking
        
        for col in df.columns:
            strategy = self.strategies.get(col, 'none')
            
            if strategy == 'none':
                continue
            
            # Track which rows are missing BEFORE imputation
            missing_mask = result[col].isna()
            missing_before = missing_mask.sum()
            
            if missing_before == 0:
                continue
            
            # Store row indices that will be imputed
            imputed_row_indices = result[missing_mask].index.tolist()
            
            try:
                if strategy == 'mean':
                    numeric = pd.to_numeric(result[col], errors='coerce')
                    fill_value = numeric.mean()
                    result[col] = numeric.fillna(fill_value)
                    
                elif strategy == 'median':
                    numeric = pd.to_numeric(result[col], errors='coerce')
                    fill_value = numeric.median()
                    result[col] = numeric.fillna(fill_value)
                    
                elif strategy == 'mode':
                    mode_value = result[col].mode()
                    if len(mode_value) > 0:
                        result[col] = result[col].fillna(mode_value.iloc[0])
                
                missing_after = result[col].isna().sum()
                imputed = missing_before - missing_after
                
                if imputed > 0:
                    imputed_counts[col] = imputed
                    self.imputed_rows[col] = imputed_row_indices[:imputed]  # Only rows actually imputed
                    self.logger.debug(f"  Imputed {imputed} values in '{col}' using {strategy}")
                    
            except Exception as e:
                self.logger.warning(f"Could not impute '{col}': {e}")
        
        total_imputed = sum(imputed_counts.values())
        self.logger.info(f"  Total values imputed: {total_imputed}")
        
        return result, imputed_counts
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """Fit and transform in one step."""
        self.fit(df)
        return self.transform(df)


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
        self, 
        df: pd.DataFrame,
        method: str = 'both'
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
        
        outliers = {}
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        for col in numeric_cols:
            col_outliers = set()
            series = df[col].dropna()
            
            if len(series) < 10:
                continue
            
            # IQR method
            if method in ('iqr', 'both', 'all'):
                iqr_outliers = self._detect_iqr_outliers(series)
                col_outliers.update(iqr_outliers)
            
            # Z-score method
            if method in ('zscore', 'all'):
                zscore_outliers = self._detect_zscore_outliers(series)
                col_outliers.update(zscore_outliers)
            
            # Isolation Forest
            if method in ('isolation_forest', 'both', 'all') and len(series) > 50:
                if_outliers = self._detect_isolation_forest_outliers(series)
                
                if method == 'both':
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
    
    def _detect_zscore_outliers(self, series: pd.Series, threshold: float = 3.0) -> List[int]:
        """
        Detect outliers using Z-score method.
        
        Args:
            series: Numeric series to analyze
            threshold: Z-score threshold (default 3.0 = 3 standard deviations)
            
        Returns:
            List of outlier indices
        """
        try:
            z_scores = np.abs(stats.zscore(series, nan_policy='omit'))
            outlier_mask = z_scores > threshold
            return series[outlier_mask].index.tolist()
        except Exception:
            return []
    
    def _detect_isolation_forest_outliers(self, series: pd.Series) -> List[int]:
        """Detect outliers using Isolation Forest."""
        try:
            X = series.values.reshape(-1, 1)
            
            iso_forest = IsolationForest(
                contamination=self.contamination,
                random_state=42,
                n_jobs=-1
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
        flag_column: str = '_outlier_flag'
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
    
    def process(
        self, 
        df: pd.DataFrame,
        score_columns: bool = True,
        impute_missing: bool = True,
        detect_outliers: bool = True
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
            result, self.imputed_counts = self.smart_imputer.fit_transform(result)
        
        # Detect outliers
        if detect_outliers:
            self.outlier_indices = self.outlier_detector.detect_outliers(result)
            # Flag but don't remove outliers
            if self.outlier_indices:
                result = self.outlier_detector.flag_outliers(result, self.outlier_indices)
        
        return result
    
    def get_low_value_columns(self, threshold: float = 30.0) -> List[str]:
        """Get columns with low importance scores."""
        return self.importance_scorer.get_low_importance_columns(threshold)
    
    def save_models(self):
        """Save trained models to disk."""
        state = {
            'strategies': self.smart_imputer.strategies,
            'column_stats': self.smart_imputer.column_stats
        }
        
        model_path = self.model_dir / "classical_state.pkl"
        joblib.dump(state, model_path)
        self.logger.info(f"Saved classical ML state to {model_path}")
    
    def load_models(self) -> bool:
        """Load trained models from disk."""
        model_path = self.model_dir / "classical_state.pkl"
        
        if model_path.exists():
            state = joblib.load(model_path)
            self.smart_imputer.strategies = state.get('strategies', {})
            self.smart_imputer.column_stats = state.get('column_stats', {})
            self.logger.info("Loaded classical ML state")
            return True
        
        return False


def process_with_ml(
    df: pd.DataFrame,
    score_columns: bool = True,
    impute_missing: bool = True,
    detect_outliers: bool = True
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
