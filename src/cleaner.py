"""
Main Cleaner Orchestrator for the Hybrid Intelligent Dataset Cleaner.
Coordinates all cleaning stages: Profiling → Rules → ML → DL → Output.
"""

from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from .utils import (
    get_logger,
    load_dataset_with_diagnostics,
    LoadDiagnostics,
    DatasetLoadError,
    REPORTS_DIR,
)
from .profiler import DataProfiler, DatasetProfile
from .rule_engine import RuleEngine, CleaningAction
from .validator import (
    DataValidator,
    ValidationResult,
    DatasetValidator,
    PipelineSafetyResult,
)
from .reporter import ReportGenerator
from .export_manager import ExportManager
from .parsing import parse_date, schema_fingerprint, normalize_header, unique_headers
from .configuration import validate_config


# ============================================================================
# DATA CLASSES
# ============================================================================
@dataclass
class CleaningResult:
    """Complete result of the cleaning process."""

    success: bool
    original_file: str
    cleaned_csv_path: Optional[Path] = None
    cleaned_excel_path: Optional[Path] = None
    strict_csv_path: Optional[Path] = None
    strict_excel_path: Optional[Path] = None
    review_csv_path: Optional[Path] = None
    review_excel_path: Optional[Path] = None
    report_path: Optional[Path] = None
    markdown_report_path: Optional[Path] = None
    original_profile: Optional[DatasetProfile] = None
    cleaned_profile: Optional[DatasetProfile] = None
    total_actions: int = 0
    actions_summary: Dict[str, int] = field(default_factory=dict)
    rows_removed: int = 0
    columns_removed: int = 0
    values_imputed: int = 0
    anomalies_flagged: int = 0
    validation_issues: int = 0
    imputed_columns: Dict[str, int] = field(default_factory=dict)
    processing_time_seconds: float = 0.0
    error_message: Optional[str] = None
    # Evidence-backed ingestion + safety provenance
    load_diagnostics: Optional[LoadDiagnostics] = None
    pipeline_safety: Optional[PipelineSafetyResult] = None
    failure_class: Optional[str] = None
    safety_passed: Optional[bool] = None
    powerbi_manifest_path: Optional[Path] = None
    accepted_rows: int = 0
    review_rows: int = 0
    columns_added: int = 0
    audit_json_path: Optional[Path] = None
    excluded_rows: int = 0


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
        self, config: Optional[Dict[str, Any]] = None, output_dir: Optional[Path] = None
    ):
        """
        Initialize the hybrid cleaner.

        Args:
            config: Configuration overrides
            output_dir: Directory for output files
        """
        self.logger = get_logger()
        self.config = config or {}
        validate_config(self.config)
        self.output_dir = output_dir or REPORTS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self.profiler = DataProfiler()
        rule_config = dict(self.config.get("rules", {}))
        export_config = self.config.get("export", {})
        rule_config["preserve_columns"] = export_config.get("required_columns", [])
        if export_config.get("exclude_rows_min_issues") is not None:
            rule_config["preserve_columns"] = rule_config[
                "preserve_columns"
            ] + export_config.get("exclude_rows_columns", [])
        self.rule_engine = RuleEngine(rule_config)
        self._ml_cleaner = None
        self._dl_detector = None
        self.validator = DataValidator(self.config.get("validation", {}))
        _safety_cfg = self.config.get("safety", {})
        self.safety_validator = DatasetValidator(
            allow_row_drops=_safety_cfg.get("allow_row_drops", True),
            max_null_increase_pct=_safety_cfg.get("max_null_increase_pct", 5.0),
            allow_column_drops=_safety_cfg.get("allow_column_drops", True),
        )
        self.reporter = ReportGenerator(output_dir=self.output_dir)
        self.export_manager = ExportManager(self.config.get("export", {}))

        # Configuration
        self.apply_rules = self.config.get("apply_rules", True)
        self.apply_ml = self.config.get("apply_ml", False)
        self.apply_dl = self.config.get("apply_dl", False)
        self.apply_validation = self.config.get("apply_validation", True)
        self.generate_report = self.config.get("generate_report", True)
        self.generate_markdown_report = self.config.get(
            "generate_markdown_report", False
        )
        self.report_formats = self.config.get("report_formats", None)
        self.remove_outlier_flag = self.config.get("remove_outlier_flag", True)

        # Tracking
        self.all_actions: List[CleaningAction] = []
        self.validation_result: Optional[ValidationResult] = None
        self.deep_anomalies_flagged = 0
        self.model_review_indices = []
        self.pipeline_safety: Optional[PipelineSafetyResult] = None
        self.load_diagnostics: Optional[LoadDiagnostics] = None

    @property
    def ml_cleaner(self):
        if self._ml_cleaner is None:
            from .classical_ml import ClassicalMLCleaner

            self._ml_cleaner = ClassicalMLCleaner()
        return self._ml_cleaner

    @property
    def dl_detector(self):
        if self._dl_detector is None:
            from .deep_learning import DeepAnomalyDetector

            self._dl_detector = DeepAnomalyDetector(
                contamination=self.config.get("anomaly_contamination", 0.05)
            )
        return self._dl_detector

    @property
    def imputed_counts(self):
        return self._ml_cleaner.imputed_counts if self._ml_cleaner is not None else {}

    @property
    def outlier_indices(self):
        return self._ml_cleaner.outlier_indices if self._ml_cleaner is not None else {}

    def clean_file(
        self, input_path: str, output_name: Optional[str] = None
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
        input_file = Path(input_path)
        self.load_diagnostics = None
        self.pipeline_safety = None

        self.logger.info("=" * 60)
        self.logger.info("[bold magenta]HYBRID INTELLIGENT DATASET CLEANER[/]")
        self.logger.info("=" * 60)
        self.logger.info(f"Input: {input_file}")

        try:
            if output_name and (
                Path(output_name).name != output_name
                or output_name in {".", ".."}
                or any(c in output_name for c in '<>:"/\\|?*')
            ):
                raise ValueError(
                    "Output name must be a plain filename without path or reserved characters"
                )
            # Load dataset with structured ingestion diagnostics
            try:
                df, self.load_diagnostics = load_dataset_with_diagnostics(
                    input_file, **self.config.get("load", {})
                )
            except DatasetLoadError as load_err:
                self.load_diagnostics = load_err.diagnostics
                raise

            # Clean the data
            cleaned_df, original_profile, cleaned_profile = self.clean_dataframe(
                df, filename=input_file.name
            )

            # Generate output name
            final_output_name = output_name
            if final_output_name is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                final_output_name = f"{input_file.stem}_cleaned_{timestamp}"

            # Save outputs using ExportManager
            output_base = self.output_dir / final_output_name
            if any(self.output_dir.glob(final_output_name + "*")):
                raise ValueError(
                    "Output files already exist; use a different output name"
                )
            self.export_manager.config.update(
                {
                    k: v
                    for k, v in self.config.get("rules", {}).items()
                    if k in {"decimal_separator", "thousands_separator", "dayfirst"}
                }
            )
            self.export_manager.column_types = {
                normalize_header(k): v
                for k, v in self.config.get("rules", {}).get("column_types", {}).items()
            }
            self.export_manager.row_issues = {}
            if self.validation_result:
                for issue in self.validation_result.issues:
                    for idx in issue.row_indices:
                        self.export_manager.row_issues.setdefault(idx, []).append(
                            f"{issue.column}: {issue.issue_type}"
                        )
            for idx in self.model_review_indices:
                self.export_manager.row_issues.setdefault(idx, []).append(
                    "model_flag: review_required"
                )
            if self._ml_cleaner:
                for indices in self.outlier_indices.values():
                    for idx in indices:
                        self.export_manager.row_issues.setdefault(idx, []).append(
                            "statistical_outlier: review_required"
                        )
                for col, indices in self._ml_cleaner.smart_imputer.imputed_rows.items():
                    for idx in indices:
                        self.export_manager.row_issues.setdefault(idx, []).append(
                            f"{col}: estimated_value"
                        )
            export_results = self.export_manager.export(cleaned_df, output_base)
            excluded_rows = export_results["excluded_row_count"]
            if excluded_rows:
                self.all_actions.append(
                    CleaningAction(
                        operation_id="exclude_rows_from_export",
                        column=None,
                        category="row_cleaning",
                        description="Excluded rows with the configured number of unresolved problem fields from the cleaned export",
                        rows_affected=excluded_rows,
                    )
                )

            # Generate report
            report_path = None
            processing_time = (datetime.now() - start_time).total_seconds()
            if self.generate_report:
                outliers_count = sum(len(v) for v in self.outlier_indices.values())
                validation_count = (
                    self.validation_result.total_issues if self.validation_result else 0
                )

                report_path = self.reporter.generate_report(
                    original_profile=original_profile,
                    cleaned_profile=cleaned_profile,
                    actions=self.all_actions,
                    output_name=final_output_name,
                    processing_time=processing_time,
                    imputed_columns=dict(self.imputed_counts),
                    outliers_flagged=outliers_count,
                    validation_issues=validation_count,
                    strict_rows=export_results.get("strict_row_count"),
                    review_rows=export_results.get("review_row_count"),
                    report_formats=self.report_formats,
                    load_diagnostics=self.load_diagnostics,
                    pipeline_safety=self.pipeline_safety,
                    export_files={
                        key: path
                        for key, path in export_results.items()
                        if isinstance(path, Path)
                    },
                    review_reasons=self.export_manager.review_reasons,
                    excluded_rows=excluded_rows,
                )

            audit_json = self.output_dir / f"{final_output_name}_report.json"
            result = CleaningResult(
                success=True,
                original_file=str(input_file),
                cleaned_csv_path=export_results.get("csv"),
                cleaned_excel_path=export_results.get("excel"),
                strict_csv_path=export_results.get("strict_csv"),
                strict_excel_path=export_results.get("strict_excel"),
                review_csv_path=export_results.get("review_csv"),
                review_excel_path=export_results.get("review_excel"),
                report_path=report_path,
                audit_json_path=audit_json if audit_json.is_file() else None,
                original_profile=original_profile,
                cleaned_profile=cleaned_profile,
                total_actions=len(self.all_actions),
                actions_summary=self._summarize_actions(),
                rows_removed=original_profile.rows - cleaned_profile.rows,
                columns_removed=max(
                    0, original_profile.columns - cleaned_profile.columns
                ),
                columns_added=max(
                    0, cleaned_profile.columns - original_profile.columns
                ),
                powerbi_manifest_path=export_results.get("manifest"),
                accepted_rows=export_results["strict_row_count"],
                review_rows=export_results["review_row_count"],
                excluded_rows=excluded_rows,
                values_imputed=sum(self.imputed_counts.values()),
                anomalies_flagged=self.deep_anomalies_flagged,
                validation_issues=self.validation_result.total_issues
                if self.validation_result
                else 0,
                imputed_columns=dict(self.imputed_counts),
                processing_time_seconds=round(processing_time, 2),
                load_diagnostics=self.load_diagnostics,
                pipeline_safety=self.pipeline_safety,
                safety_passed=(
                    self.pipeline_safety.passed if self.pipeline_safety else None
                ),
                failure_class=(
                    self.load_diagnostics.failure_class
                    if self.load_diagnostics
                    else None
                ),
            )

            if self.generate_markdown_report:
                result.markdown_report_path = self.reporter.generate_markdown_report(
                    result, output_name=final_output_name
                )

            self._log_result(result)
            return result

        except Exception as e:
            processing_time = (datetime.now() - start_time).total_seconds()
            # Classify the failure for honest, structured reporting
            failure_class = None
            if self.load_diagnostics is not None:
                failure_class = self.load_diagnostics.failure_class
            if failure_class is None:
                failure_class = e.__class__.__name__
            self.logger.error(f"Cleaning failed [{failure_class}]: {e}")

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
                error_message=str(e),
                load_diagnostics=self.load_diagnostics,
                failure_class=failure_class,
            )

    def clean_dataframe(
        self, df: pd.DataFrame, filename: str = "dataset"
    ) -> Tuple[pd.DataFrame, DatasetProfile, DatasetProfile]:
        """
        Clean a DataFrame through all pipeline stages.

        Args:
            df: Input DataFrame
            filename: Name for reporting

        Returns:
            Tuple of (cleaned DataFrame, original profile, cleaned profile)
        """
        if not isinstance(df, pd.DataFrame) or df.shape[1] == 0:
            raise ValueError("Input must be a table with at least one column")
        if len(df) == 0:
            raise ValueError("Input has no data rows")
        df = df.copy().reset_index(drop=True)
        df.columns = [str(name) for name in df.columns]
        if self._ml_cleaner is not None:
            self._ml_cleaner.reset()

        self.all_actions = []
        self.validation_result = None
        self.deep_anomalies_flagged = 0
        self.model_review_indices = []
        self.pipeline_safety = None

        # Snapshot the raw input for end-to-end safety reconciliation.
        df_before = df.copy()

        # Stage 1: Profile original data
        self.logger.info("")
        self.logger.info("[bold yellow]STAGE 1: DATA PROFILING[/]")
        original_profile = self.profiler.profile(df, filename)

        # Stage 2: Rule-based cleaning
        if self.apply_rules:
            self.logger.info("")
            self.logger.info("[bold yellow]STAGE 2: RULE-BASED CLEANING[/]")
            rule_result = self.rule_engine.clean(df, profile=original_profile)
            df = rule_result.cleaned_df
            self.all_actions.extend(rule_result.actions)

        schema_hash = schema_fingerprint(df)

        # Stage 3: Classical ML processing
        if self.apply_ml:
            self.logger.info("")
            self.logger.info("[bold yellow]STAGE 3: CLASSICAL ML PROCESSING[/]")

            # Reuse trained strategies when a model exists for this schema.
            if self.ml_cleaner.load_models(f"classical_state_{schema_hash}.pkl"):
                self.logger.info(
                    f"  Using trained classical model for schema {schema_hash}"
                )
            else:
                self.logger.info(
                    f"  No trained classical model for schema {schema_hash}; estimating from this file"
                )

            df = self.ml_cleaner.process(
                df,
                impute_missing=self.config.get("impute_missing", False),
                detect_outliers=True,
            )

            # Record imputation actions
            for col, count in self.imputed_counts.items():
                strategy = self.ml_cleaner.smart_imputer.strategies.get(col, "unknown")
                self.all_actions.append(
                    CleaningAction(
                        action_type="imputation",
                        column=col,
                        description=f"Imputed {count} missing values in '{col}' using {strategy}",
                        rows_affected=count,
                    )
                )

        # Stage 3.5: Data Validation (flag issues, don't delete)
        if self.apply_validation:
            self.logger.info("")
            self.logger.info("[bold yellow]STAGE 3.5: DATA VALIDATION[/]")
            self.validation_result = self.validator.validate(df)

            # Record validation issues as actions
            for issue in self.validation_result.issues:
                self.all_actions.append(
                    CleaningAction(
                        action_type="validation",
                        column=issue.column,
                        description=f"{issue.issue_type.upper()}: {issue.description}",
                        rows_affected=len(issue.row_indices),
                        was_applied=False,
                    )
                )

        # Stage 4: Deep learning anomaly detection
        if self.apply_dl:
            self.logger.info("")
            self.logger.info("[bold yellow]STAGE 4: DEEP LEARNING ANALYSIS[/]")

            # Try to load pre-trained model or use fitted model
            dl_model_reused = self.dl_detector.load_model(
                f"autoencoder_model_{schema_hash}.pkl"
            )
            if not dl_model_reused:
                if not self.config.get("fit_dl_on_input", False):
                    raise ValueError(
                        f"No matching trained anomaly model for schema {schema_hash} "
                        f"(models/deep_learning/autoencoder_model_{schema_hash}.pkl). "
                        "Train on clean data with the same columns, or set fit_dl_on_input=true"
                    )
                self.dl_detector.fit(df)

            if not self.dl_detector.is_fitted:
                raise ValueError(
                    "Anomaly detector is not fitted; check optional dependencies and training data"
                )
            # Detect anomalies
            anomalies, scores = self.dl_detector.detect_anomalies(
                df, return_scores=True
            )

            anomaly_count = anomalies.sum()
            self.deep_anomalies_flagged = int(anomaly_count)
            self.model_review_indices = df.index[anomalies].tolist()
            if anomaly_count > 0:
                basis = (
                    "pre-trained model"
                    if dl_model_reused
                    else "model fitted on this dataset (no matching trained model)"
                )
                self.all_actions.append(
                    CleaningAction(
                        action_type="anomaly_detection",
                        column=None,
                        description=f"Flagged {anomaly_count} potential anomalies via deep learning ({basis})",
                        rows_affected=anomaly_count,
                    )
                )

        # Stage 5: Final cleanup
        self.logger.info("")
        self.logger.info("[bold yellow]STAGE 5: FINAL CLEANUP[/]")

        # Remove internal flag columns if configured
        if self.remove_outlier_flag:
            flag_cols = [
                c
                for c in ("_outlier_flag",)
                if c in df.columns and c not in df_before.columns
            ]
            if flag_cols:
                df = df.drop(columns=flag_cols)
                self.logger.info(f"  Removed {len(flag_cols)} internal flag columns")

        # Stage 5.5: Pipeline safety reconciliation (before/after evidence)
        self.logger.info("")
        self.logger.info("[bold yellow]STAGE 5.5: PIPELINE SAFETY CHECKS[/]")
        expected_drops = sum(
            int(a.rows_affected)
            for a in self.all_actions
            if a.was_applied
            and a.action_type
            in {"remove_blank_rows", "exact_duplicate_rows", "remove_header"}
        )
        # Reconcile renamed headers using their recorded positional mapping.
        safety_before = df_before.copy()
        safety_before.columns = unique_headers(safety_before.columns)
        self.pipeline_safety = self.safety_validator.run_pipeline_checks(
            safety_before, df, expected_drops=expected_drops
        )
        for violation in self.pipeline_safety.violations:
            self.all_actions.append(
                CleaningAction(
                    action_type="validation",
                    column=None,
                    description=f"SAFETY[{violation.severity}] {violation.check}: {violation.message}",
                    rows_affected=0,
                    was_applied=False,
                )
            )
        if not self.pipeline_safety.passed:
            raise ValueError(
                "Pipeline safety checks failed; exports withheld. Inspect the source and configuration"
            )
        sort_by = self.config.get("sort_by", [])
        if sort_by:
            if set(sort_by) - set(df.columns):
                raise ValueError("Configured sort columns are absent")
            df = df.sort_values(sort_by, kind="stable", na_position="last")
        for col in self.config.get("derive_date_parts", []):
            if col not in df.columns:
                raise ValueError(
                    f"Date parts require a fully parsed datetime column: {col}"
                )
            parsed = df[col].map(parse_date)
            if parsed.notna().sum() != df[col].notna().sum():
                raise ValueError(
                    f"Date parts require a fully parsed datetime column: {col}"
                )
            names = [
                col + "_date",
                col + "_year",
                col + "_month",
                col + "_day",
            ]
            if set(names) & set(df.columns):
                raise ValueError("Derived date columns would overwrite source columns")
            df[names[0]] = parsed.map(
                lambda value: value.date() if pd.notna(value) else None
            )
            for name, part in zip(names[1:], ("year", "month", "day")):
                df[name] = parsed.map(
                    lambda value: getattr(value, part) if pd.notna(value) else None
                ).astype("Int64")

        if self.apply_rules:
            df = self._split_timestamps(df)

        # Profile cleaned data
        cleaned_profile = self.profiler.profile(df, f"{filename}_cleaned")

        return df, original_profile, cleaned_profile

    def _split_timestamps(self, df):
        """Export clock times after model matching and validation, preserving offsets."""
        time_columns = []
        for column in list(df.columns):
            series = df[column]
            if not (
                pd.api.types.is_object_dtype(series)
                or pd.api.types.is_datetime64_any_dtype(series)
            ):
                continue
            timed = series.map(
                lambda value: isinstance(value, datetime) and pd.notna(value)
            )
            if not timed.any():
                continue
            clock = column + "_time"
            suffix = 2
            while clock in df.columns:
                clock = f"{column}_time_{suffix}"
                suffix += 1
            # Object storage keeps valid dates typed while retaining invalid source text.
            dates = series.astype(object).copy()
            dates.loc[timed] = series.loc[timed].map(datetime.date)
            times = pd.Series(None, index=series.index, dtype=object)
            times.loc[timed] = series.loc[timed].map(
                lambda value: (
                    value.isoformat().split("T", 1)[1]
                    if value.tzinfo is not None
                    else value.time()
                )
            )
            df[column] = dates
            df.insert(df.columns.get_loc(column) + 1, clock, times)
            time_columns.append(clock)
            self.all_actions.append(
                CleaningAction(
                    operation_id="split_timestamp",
                    category="date_cleaning",
                    column=column,
                    description=f"Separated source clock times into '{clock}'",
                    rows_affected=int(timed.sum()),
                )
            )
        df.attrs["cleaniq_time_columns"] = time_columns
        return df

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
        produced = [
            ("CSV", result.cleaned_csv_path),
            ("Excel", result.cleaned_excel_path),
            ("Strict CSV", result.strict_csv_path),
            ("Strict Excel", result.strict_excel_path),
            ("Review CSV", result.review_csv_path),
            ("Review Excel", result.review_excel_path),
        ]
        for label, path in produced:
            if path:
                self.logger.info(f"  {label}: {path}")
        if result.report_path:
            self.logger.info(f"  Report: {result.report_path}")
        if result.markdown_report_path:
            self.logger.info(f"  Markdown report: {result.markdown_report_path}")
