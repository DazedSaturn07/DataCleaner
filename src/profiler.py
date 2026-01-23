"""
Data Profiler for the Hybrid Intelligent Dataset Cleaner.
Provides comprehensive dataset analysis and quality metrics.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime

from .utils import (
    get_logger, get_column_profile, infer_column_type,
    validate_dataframe, console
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
    data_types_summary: Dict[str, int]
    issues_summary: List[str]
    near_constant_columns: List[str] = field(default_factory=list)  # Columns with >95% same value
    constant_columns: List[str] = field(default_factory=list)  # Columns with 100% same value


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
        
        for col in df.columns:
            col_profile = self._profile_column(df[col])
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
        
        # Calculate overall quality score
        if column_profiles:
            quality_scores = [cp.quality_score for cp in column_profiles]
            overall_quality = sum(quality_scores) / len(quality_scores)
        else:
            overall_quality = 0.0
        
        # Add dataset-level issues
        if validation['duplicate_pct'] > 0:
            all_issues.append(f"Dataset has {validation['duplicate_rows']} duplicate rows ({validation['duplicate_pct']}%)")
        
        if validation['missing_pct'] > 20:
            all_issues.append(f"High overall missing rate: {validation['missing_pct']}%")
        
        profile = DatasetProfile(
            filename=filename,
            timestamp=datetime.now().isoformat(),
            rows=validation['rows'],
            columns=validation['columns'],
            memory_mb=validation['memory_mb'],
            total_missing_pct=validation['missing_pct'],
            duplicate_rows=validation['duplicate_rows'],
            column_profiles=column_profiles,
            overall_quality_score=round(overall_quality, 2),
            data_types_summary=type_counts,
            issues_summary=all_issues,
            near_constant_columns=near_constant_cols,
            constant_columns=constant_cols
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
                is_near_constant = mode_pct > 0.95 and stats['unique_count'] > 1
        
        # Detect issues
        issues = self._detect_column_issues(series, stats)
        
        # Calculate quality score (0-100)
        quality_score = self._calculate_quality_score(stats, issues)
        
        return ColumnProfile(
            name=stats['name'],
            dtype=stats['dtype'],
            inferred_type=stats['inferred_type'],
            total_count=stats['total_count'],
            missing_count=stats['missing_count'],
            missing_pct=stats['missing_pct'],
            unique_count=stats['unique_count'],
            unique_pct=stats['unique_pct'],
            quality_score=quality_score,
            is_near_constant=is_near_constant,
            mode_value=mode_value,
            mode_frequency=mode_frequency,
            issues=issues,
            statistics={k: v for k, v in stats.items() if k not in [
                'name', 'dtype', 'inferred_type', 'total_count',
                'missing_count', 'missing_pct', 'unique_count', 'unique_pct'
            ]}
        )
    
    def _detect_column_issues(
        self, 
        series: pd.Series, 
        stats: Dict[str, Any]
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
        if stats['missing_pct'] > 0:
            if stats['missing_pct'] > 50:
                issues.append(f"High missing rate: {stats['missing_pct']}%")
            elif stats['missing_pct'] > 20:
                issues.append(f"Moderate missing rate: {stats['missing_pct']}%")
        
        # Constant columns (only one unique value)
        if stats['unique_count'] == 1:
            issues.append("Constant column (single value)")
        
        # High cardinality for categorical
        if stats['inferred_type'] == 'categorical':
            if stats['unique_pct'] > 50:
                issues.append("High cardinality categorical - may need review")
        
        # Numeric outliers
        if stats['inferred_type'] == 'numeric' and 'std' in stats:
            if stats['std'] > 0:
                # Check for extreme values using IQR
                q1 = stats.get('q1', 0)
                q3 = stats.get('q3', 0)
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                
                non_null = pd.to_numeric(series.dropna(), errors='coerce').dropna()
                outliers = ((non_null < lower_bound) | (non_null > upper_bound)).sum()
                
                if outliers > 0:
                    outlier_pct = round(outliers / len(non_null) * 100, 2)
                    if outlier_pct > 5:
                        issues.append(f"Contains {outliers} potential outliers ({outlier_pct}%)")
        
        # Check for whitespace issues
        if series.dtype == 'object':
            non_null = series.dropna()
            if len(non_null) > 0:
                sample = non_null.astype(str)
                has_leading_space = (sample != sample.str.lstrip()).any()
                has_trailing_space = (sample != sample.str.rstrip()).any()
                
                if has_leading_space or has_trailing_space:
                    issues.append("Contains leading/trailing whitespace")
        
        # Empty strings
        if series.dtype == 'object':
            empty_strings = (series.astype(str).str.strip() == '').sum()
            if empty_strings > 0:
                issues.append(f"Contains {empty_strings} empty strings")
        
        return issues
    
    def _calculate_quality_score(
        self, 
        stats: Dict[str, Any], 
        issues: List[str]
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
        missing_penalty = min(stats['missing_pct'] * 0.6, 30)
        score -= missing_penalty
        
        # Deduct for each issue (up to -5 each)
        issue_penalty = min(len(issues) * 5, 20)
        score -= issue_penalty
        
        # Bonus for zero missing (+5)
        if stats['missing_pct'] == 0:
            score = min(score + 5, 100)
        
        return max(round(score, 2), 0)
    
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
        self, 
        profile: DatasetProfile
    ) -> Dict[str, List[str]]:
        """
        Generate cleaning recommendations based on profile.
        
        Args:
            profile: Dataset profile
            
        Returns:
            Dictionary of recommended actions by category
        """
        recommendations = {
            'formatting': [],
            'imputation': [],
            'removal': [],
            'review': []
        }
        
        for col_profile in profile.column_profiles:
            col_name = col_profile.name
            
            for issue in col_profile.issues:
                if 'whitespace' in issue.lower():
                    recommendations['formatting'].append(
                        f"Strip whitespace from '{col_name}'"
                    )
                
                if 'missing' in issue.lower():
                    if col_profile.missing_pct > 80:
                        recommendations['review'].append(
                            f"Review column '{col_name}' - {col_profile.missing_pct}% missing"
                        )
                    else:
                        recommendations['imputation'].append(
                            f"Impute missing values in '{col_name}' ({col_profile.missing_pct}%)"
                        )
                
                if 'constant' in issue.lower():
                    recommendations['review'].append(
                        f"Column '{col_name}' has only one value - consider removal"
                    )
                
                if 'empty strings' in issue.lower():
                    recommendations['formatting'].append(
                        f"Replace empty strings with null in '{col_name}'"
                    )
        
        # Duplicate rows
        if profile.duplicate_rows > 0:
            recommendations['removal'].append(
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
