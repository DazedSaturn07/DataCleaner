"""
Main Cleaner Orchestrator for the Hybrid Intelligent Dataset Cleaner.
Coordinates all cleaning stages: Profiling → Rules → ML → DL → Output.
"""

import os
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd
import numpy as np

from .utils import (
    get_logger, load_dataset, save_dataset, validate_dataframe,
    REPORTS_DIR, DATA_DIR
)
from .profiler import DataProfiler, DatasetProfile
from .rule_engine import RuleEngine, RuleEngineResult, CleaningAction
from .classical_ml import ClassicalMLCleaner
from .deep_learning import DeepAnomalyDetector
from .validator import DataValidator, ValidationResult
from .reporter import ReportGenerator


# ============================================================================
# DATA CLASSES
# ============================================================================
@dataclass
class CleaningResult:
    """Complete result of the cleaning process."""
    success: bool
    original_file: str
    cleaned_csv_path: Optional[Path]
    cleaned_excel_path: Optional[Path]
    report_path: Optional[Path]
    original_profile: Optional[DatasetProfile]
    cleaned_profile: Optional[DatasetProfile]
    total_actions: int
    actions_summary: Dict[str, int]
    rows_removed: int
    columns_removed: int
    values_imputed: int
    anomalies_flagged: int
    validation_issues: int = 0
    imputed_columns: Dict[str, int] = field(default_factory=dict)
    processing_time_seconds: float = 0.0
    error_message: Optional[str] = None


# ============================================================================
# HYBRID CLEANER (MAIN CLASS)
# ============================================================================
class HybridCleaner:
    """
    Main orchestrator that coordinates all cleaning stages.
    
    Pipeline:
    1. Data Profiling (statistics only)
    2. Rule Engine (safety & formatting)
    3. Classical ML (decision support)
    4. Deep Learning (pattern & anomaly detection)
    5. Final Output (cleaned data + report)
    """
    
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        output_dir: Optional[Path] = None
    ):
        """
        Initialize the hybrid cleaner.
        
        Args:
            config: Configuration overrides
            output_dir: Directory for output files
        """
        self.logger = get_logger()
        self.config = config or {}
        self.output_dir = output_dir or REPORTS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.profiler = DataProfiler()
        self.rule_engine = RuleEngine(self.config.get('rules', {}))
        self.ml_cleaner = ClassicalMLCleaner()
        self.dl_detector = DeepAnomalyDetector(
            contamination=self.config.get('anomaly_contamination', 0.05)
        )
        self.validator = DataValidator(self.config.get('validation', {}))
        self.reporter = ReportGenerator(output_dir=self.output_dir)
        
        # Configuration
        self.apply_rules = self.config.get('apply_rules', True)
        self.apply_ml = self.config.get('apply_ml', True)
        self.apply_dl = self.config.get('apply_dl', True)
        self.apply_validation = self.config.get('apply_validation', True)
        self.generate_report = self.config.get('generate_report', True)
        self.remove_outlier_flag = self.config.get('remove_outlier_flag', True)
        
        # Tracking
        self.all_actions: List[CleaningAction] = []
        self.validation_result: Optional[ValidationResult] = None
    
    def clean_file(
        self, 
        input_path: str,
        output_name: Optional[str] = None
    ) -> CleaningResult:
        """
        Clean a dataset file and produce cleaned outputs.
        
        Args:
            input_path: Path to input CSV or Excel file
            output_name: Base name for output files (optional)
            
        Returns:
            CleaningResult with all processing details
        """
        start_time = datetime.now()
        input_path = Path(input_path)
        
        self.logger.info("=" * 60)
        self.logger.info("[bold magenta]HYBRID INTELLIGENT DATASET CLEANER[/]")
        self.logger.info("=" * 60)
        self.logger.info(f"Input: {input_path}")
        
        try:
            # Load dataset
            df = load_dataset(input_path)
            
            # Clean the data
            cleaned_df, original_profile, cleaned_profile = self.clean_dataframe(
                df, 
                filename=input_path.name
            )
            
            # Generate output name
            if output_name is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_name = f"{input_path.stem}_cleaned_{timestamp}"
            
            # Save outputs
            output_base = self.output_dir / output_name
            csv_path, excel_path = save_dataset(cleaned_df, output_base)
            
            # Generate report
            report_path = None
            if self.generate_report:
                outliers_count = sum(len(v) for v in self.ml_cleaner.outlier_indices.values())
                validation_count = self.validation_result.total_issues if self.validation_result else 0
                
                report_path = self.reporter.generate_report(
                    original_profile=original_profile,
                    cleaned_profile=cleaned_profile,
                    actions=self.all_actions,
                    output_name=output_name,
                    imputed_columns=dict(self.ml_cleaner.imputed_counts),
                    outliers_flagged=outliers_count,
                    validation_issues=validation_count
                )
            
            # Calculate metrics
            processing_time = (datetime.now() - start_time).total_seconds()
            
            result = CleaningResult(
                success=True,
                original_file=str(input_path),
                cleaned_csv_path=csv_path,
                cleaned_excel_path=excel_path,
                report_path=report_path,
                original_profile=original_profile,
                cleaned_profile=cleaned_profile,
                total_actions=len(self.all_actions),
                actions_summary=self._summarize_actions(),
                rows_removed=original_profile.rows - cleaned_profile.rows,
                columns_removed=original_profile.columns - cleaned_profile.columns,
                values_imputed=sum(self.ml_cleaner.imputed_counts.values()),
                anomalies_flagged=sum(
                    len(v) for v in self.ml_cleaner.outlier_indices.values()
                ),
                validation_issues=self.validation_result.total_issues if self.validation_result else 0,
                imputed_columns=dict(self.ml_cleaner.imputed_counts),
                processing_time_seconds=round(processing_time, 2)
            )
            
            self._log_result(result)
            return result
            
        except Exception as e:
            self.logger.error(f"Cleaning failed: {e}")
            processing_time = (datetime.now() - start_time).total_seconds()
            
            return CleaningResult(
                success=False,
                original_file=str(input_path),
                cleaned_csv_path=None,
                cleaned_excel_path=None,
                report_path=None,
                original_profile=None,
                cleaned_profile=None,
                total_actions=0,
                actions_summary={},
                rows_removed=0,
                columns_removed=0,
                values_imputed=0,
                anomalies_flagged=0,
                processing_time_seconds=round(processing_time, 2),
                error_message=str(e)
            )
    
    def clean_dataframe(
        self, 
        df: pd.DataFrame,
        filename: str = "dataset"
    ) -> Tuple[pd.DataFrame, DatasetProfile, DatasetProfile]:
        """
        Clean a DataFrame through all pipeline stages.
        
        Args:
            df: Input DataFrame
            filename: Name for reporting
            
        Returns:
            Tuple of (cleaned DataFrame, original profile, cleaned profile)
        """
        self.all_actions = []
        
        # Stage 1: Profile original data
        self.logger.info("")
        self.logger.info("[bold yellow]STAGE 1: DATA PROFILING[/]")
        original_profile = self.profiler.profile(df, filename)
        
        # Stage 2: Rule-based cleaning
        if self.apply_rules:
            self.logger.info("")
            self.logger.info("[bold yellow]STAGE 2: RULE-BASED CLEANING[/]")
            rule_result = self.rule_engine.clean(df)
            df = rule_result.cleaned_df
            self.all_actions.extend(rule_result.actions)
        
        # Stage 3: Classical ML processing
        if self.apply_ml:
            self.logger.info("")
            self.logger.info("[bold yellow]STAGE 3: CLASSICAL ML PROCESSING[/]")
            df = self.ml_cleaner.process(
                df,
                score_columns=True,
                impute_missing=True,
                detect_outliers=True
            )
            
            # Record imputation actions
            for col, count in self.ml_cleaner.imputed_counts.items():
                strategy = self.ml_cleaner.smart_imputer.strategies.get(col, 'unknown')
                self.all_actions.append(CleaningAction(
                    action_type="imputation",
                    column=col,
                    description=f"Imputed {count} missing values in '{col}' using {strategy}",
                    rows_affected=count
                ))
        
        # Stage 3.5: Data Validation (flag issues, don't delete)
        if self.apply_validation:
            self.logger.info("")
            self.logger.info("[bold yellow]STAGE 3.5: DATA VALIDATION[/]")
            self.validation_result = self.validator.validate(df)
            
            # Record validation issues as actions
            for issue in self.validation_result.issues:
                self.all_actions.append(CleaningAction(
                    action_type="validation",
                    column=issue.column,
                    description=f"{issue.issue_type.upper()}: {issue.description}",
                    rows_affected=len(issue.row_indices)
                ))
        
        # Stage 4: Deep learning anomaly detection
        if self.apply_dl:
            self.logger.info("")
            self.logger.info("[bold yellow]STAGE 4: DEEP LEARNING ANALYSIS[/]")
            
            # Try to load pre-trained model or use fitted model
            if not self.dl_detector.load_model():
                # Fit on current data (for standalone use)
                self.dl_detector.fit(df)
            
            # Detect anomalies
            anomalies, scores = self.dl_detector.detect_anomalies(df, return_scores=True)
            
            anomaly_count = anomalies.sum()
            if anomaly_count > 0:
                self.all_actions.append(CleaningAction(
                    action_type="anomaly_detection",
                    column=None,
                    description=f"Flagged {anomaly_count} potential anomalies via deep learning",
                    rows_affected=anomaly_count
                ))
        
        # Stage 5: Final cleanup
        self.logger.info("")
        self.logger.info("[bold yellow]STAGE 5: FINAL CLEANUP[/]")
        
        # Remove internal flag columns if configured
        if self.remove_outlier_flag:
            flag_cols = [c for c in df.columns if c.startswith('_')]
            if flag_cols:
                df = df.drop(columns=flag_cols)
                self.logger.info(f"  Removed {len(flag_cols)} internal flag columns")
        
        # Profile cleaned data
        cleaned_profile = self.profiler.profile(df, f"{filename}_cleaned")
        
        return df, original_profile, cleaned_profile
    
    def _summarize_actions(self) -> Dict[str, int]:
        """Summarize actions by type."""
        summary = {}
        for action in self.all_actions:
            action_type = action.action_type
            summary[action_type] = summary.get(action_type, 0) + 1
        return summary
    
    def _log_result(self, result: CleaningResult):
        """Log final results."""
        self.logger.info("")
        self.logger.info("=" * 60)
        self.logger.info("[bold green]CLEANING COMPLETE[/]")
        self.logger.info("=" * 60)
        self.logger.info(f"  Processing time: {result.processing_time_seconds}s")
        self.logger.info(f"  Total actions: {result.total_actions}")
        self.logger.info(f"  Rows removed: {result.rows_removed}")
        self.logger.info(f"  Values imputed: {result.values_imputed}")
        self.logger.info("")
        self.logger.info("[bold]Output files:[/]")
        self.logger.info(f"  CSV: {result.cleaned_csv_path}")
        self.logger.info(f"  Excel: {result.cleaned_excel_path}")
        if result.report_path:
            self.logger.info(f"  Report: {result.report_path}")


def clean_dataset(
    input_path: str,
    output_name: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None
) -> CleaningResult:
    """
    Convenience function to clean a dataset.
    
    Args:
        input_path: Path to input file
        output_name: Base name for outputs
        config: Configuration overrides
        
    Returns:
        CleaningResult
    """
    cleaner = HybridCleaner(config=config)
    return cleaner.clean_file(input_path, output_name)
