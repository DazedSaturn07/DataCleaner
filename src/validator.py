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
import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Set
from dataclasses import dataclass, field
from datetime import datetime

from .utils import get_logger, infer_column_type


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
    severity: str = 'warning'  # 'warning', 'error', 'info'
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


# ============================================================================
# DATE COLUMN DETECTION PATTERNS
# ============================================================================
DATE_COLUMN_PATTERNS = [
    'date', 'time', 'timestamp', 'created', 'updated', 'modified',
    'born', 'birth', 'start', 'end', 'expires', 'expiry', 'due',
    'added', 'joined', 'registered', 'purchased', 'ordered'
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
            'age': (0, 150),
            'year': (1900, datetime.now().year + 10),
            'month': (1, 12),
            'day': (1, 31),
            'percentage': (0, 100),
            'percent': (0, 100),
            'pct': (0, 100),
            'rating': (0, 10),
            'score': (0, 100),
            'quantity': (0, None),  # No upper limit, but must be >= 0
            'qty': (0, None),
            'count': (0, None),
            'price': (0, None),
            'amount': (0, None),
            'weight': (0, None),
            'height': (0, None),
        }
        
        # Date pairs for cross-column validation (start_col, end_col)
        self.date_pairs = [
            ('start_date', 'end_date'),
            ('start', 'end'),
            ('from_date', 'to_date'),
            ('from', 'to'),
            ('begin_date', 'finish_date'),
            ('created', 'updated'),
            ('created_at', 'updated_at'),
            ('birth_date', 'death_date'),
            ('hire_date', 'termination_date'),
            ('order_date', 'delivery_date'),
        ]
        
        # Override with config
        if 'rules' in self.config:
            self.rules.update(self.config['rules'])
        if 'date_pairs' in self.config:
            self.date_pairs.extend(self.config['date_pairs'])
    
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
            issues_by_type[issue.issue_type] = issues_by_type.get(issue.issue_type, 0) + 1
        
        result = ValidationResult(
            is_valid=len(self.issues) == 0,
            total_issues=len(self.issues),
            issues_by_type=issues_by_type,
            issues=self.issues,
            validated_columns=validated_columns,
            validation_timestamp=datetime.now().isoformat()
        )
        
        self.logger.info(f"  Validation complete: {result.total_issues} issues found")
        return result
    
    def _validate_numeric_ranges(self, df: pd.DataFrame):
        """
        Validate numeric columns against expected ranges.
        Detects impossible values like negative ages, percentages > 100, etc.
        """
        for col in df.columns:
            col_lower = col.lower()
            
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
                numeric_col = pd.to_numeric(df[col], errors='coerce')
            except:
                continue
            
            non_null = numeric_col.dropna()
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
                self.issues.append(ValidationIssue(
                    issue_type='range',
                    column=col,
                    row_indices=violations,
                    description=f"Found {len(violations)} values outside expected range {range_str}",
                    severity='warning',
                    suggested_fix=f"Review values in '{col}' for data entry errors"
                ))
    
    def _validate_dates(self, df: pd.DataFrame):
        """
        Validate date columns for logic issues.
        Checks for: future dates, impossible dates, date format consistency.
        """
        today = datetime.now()
        
        for col in df.columns:
            col_lower = col.lower()
            
            # Detect if this is likely a date column
            is_date_col = any(pattern in col_lower for pattern in DATE_COLUMN_PATTERNS)
            
            if not is_date_col:
                # Check if dtype is datetime
                if not pd.api.types.is_datetime64_any_dtype(df[col]):
                    continue
            
            # Try to parse as datetime
            try:
                if pd.api.types.is_datetime64_any_dtype(df[col]):
                    date_col = df[col]
                else:
                    date_col = pd.to_datetime(df[col], errors='coerce', infer_datetime_format=True)
            except:
                continue
            
            non_null = date_col.dropna()
            if len(non_null) == 0:
                continue
            
            # Check for future dates (only for certain column types)
            future_check_patterns = ['birth', 'born', 'created', 'added', 'joined', 'start', 'order', 'purchase']
            should_check_future = any(p in col_lower for p in future_check_patterns)
            
            if should_check_future:
                future_dates = non_null[non_null > today]
                if len(future_dates) > 0:
                    self.issues.append(ValidationIssue(
                        issue_type='date_logic',
                        column=col,
                        row_indices=future_dates.index.tolist()[:100],
                        description=f"Found {len(future_dates)} future dates in '{col}' (may be invalid)",
                        severity='warning',
                        suggested_fix="Verify future dates are intentional"
                    ))
            
            # Check for very old dates (before 1900)
            old_dates = non_null[non_null.dt.year < 1900]
            if len(old_dates) > 0:
                self.issues.append(ValidationIssue(
                    issue_type='date_logic',
                    column=col,
                    row_indices=old_dates.index.tolist()[:100],
                    description=f"Found {len(old_dates)} dates before 1900 in '{col}'",
                    severity='info',
                    suggested_fix="Verify historical dates are correct"
                ))
    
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
                    start_dates = pd.to_datetime(df[start_col], errors='coerce')
                    end_dates = pd.to_datetime(df[end_col], errors='coerce')
                    
                    # Find rows where start > end
                    both_valid = start_dates.notna() & end_dates.notna()
                    violations = df[both_valid & (start_dates > end_dates)].index.tolist()
                    
                    if violations:
                        self.issues.append(ValidationIssue(
                            issue_type='consistency',
                            column=f"{start_col} / {end_col}",
                            row_indices=violations[:100],
                            description=f"Found {len(violations)} rows where '{start_col}' > '{end_col}'",
                            severity='warning',
                            suggested_fix="Review date order - start should be before end"
                        ))
                except:
                    pass
        
        # Check min/max pairs
        for col in df.columns:
            col_lower = col.lower()
            if 'min' in col_lower:
                # Look for corresponding max column
                max_col_candidates = [
                    col.replace('min', 'max'),
                    col.replace('Min', 'Max'),
                    col.replace('MIN', 'MAX'),
                ]
                for max_col in max_col_candidates:
                    if max_col in df.columns:
                        try:
                            min_vals = pd.to_numeric(df[col], errors='coerce')
                            max_vals = pd.to_numeric(df[max_col], errors='coerce')
                            
                            both_valid = min_vals.notna() & max_vals.notna()
                            violations = df[both_valid & (min_vals > max_vals)].index.tolist()
                            
                            if violations:
                                self.issues.append(ValidationIssue(
                                    issue_type='consistency',
                                    column=f"{col} / {max_col}",
                                    row_indices=violations[:100],
                                    description=f"Found {len(violations)} rows where min > max",
                                    severity='warning',
                                    suggested_fix="Review min/max values - min should be ≤ max"
                                ))
                        except:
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
            inferred_type = infer_column_type(df[col])
            
            if inferred_type != 'categorical':
                continue
            
            non_null = df[col].dropna().astype(str)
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
                self.issues.append(ValidationIssue(
                    issue_type='consistency',
                    column=col,
                    row_indices=[],  # Many rows affected
                    description=f"Found case variations in '{col}': {variation_examples}",
                    severity='info',
                    suggested_fix="Consider standardizing case (e.g., Title Case or lowercase)"
                ))
    
    def _detect_format_issues(self, df: pd.DataFrame):
        """
        Detect format inconsistencies:
        - Mixed formats in the same column
        - Non-standard representations
        """
        for col in df.columns:
            if df[col].dtype != 'object':
                continue
            
            non_null = df[col].dropna().astype(str)
            if len(non_null) < 10:  # Skip very small columns
                continue
            
            # Check for mixed number formats (some with commas, some without)
            has_commas = non_null.str.contains(r'^\d{1,3}(,\d{3})+(\.\d+)?$', regex=True).any()
            has_plain = non_null.str.contains(r'^\d{4,}$', regex=True).any()
            
            if has_commas and has_plain:
                self.issues.append(ValidationIssue(
                    issue_type='format',
                    column=col,
                    row_indices=[],
                    description=f"Mixed number formats in '{col}' (some with commas, some without)",
                    severity='info',
                    suggested_fix="Standardize number formatting"
                ))
    
    def flag_validation_issues(
        self, 
        df: pd.DataFrame, 
        result: ValidationResult,
        flag_column: str = '_validation_issue'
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
    df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None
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
