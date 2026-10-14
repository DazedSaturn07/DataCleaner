"""
Report Generator for the Hybrid Intelligent Dataset Cleaner.
Generates human-readable cleaning reports in TXT and HTML formats.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import datetime
import json
import math

from jinja2 import Environment
import pandas as pd

from .utils import get_logger, REPORTS_DIR
from .profiler import DatasetProfile
from .rule_engine import CleaningAction


# ============================================================================
# HTML REPORT TEMPLATE
# ============================================================================
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Data Cleaning Report - {{ filename }}</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 1000px;
            margin: 0 auto;
            background: white;
            border-radius: 16px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }
        .header {
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        .header .subtitle {
            opacity: 0.9;
            font-size: 1.1em;
        }
        .success-badge {
            display: inline-block;
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
            padding: 8px 20px;
            border-radius: 20px;
            margin-top: 15px;
            font-weight: bold;
        }
        .content { padding: 40px; }
        .section {
            margin-bottom: 35px;
            background: #f8f9fa;
            border-radius: 12px;
            padding: 25px;
            border-left: 4px solid #667eea;
        }
        .section h2 {
            color: #1a1a2e;
            margin-bottom: 20px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .section h2::before {
            content: '';
            width: 8px;
            height: 8px;
            background: #667eea;
            border-radius: 50%;
        }
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
        }
        .stat-card {
            background: white;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            transition: transform 0.3s ease;
        }
        .stat-card:hover { transform: translateY(-5px); }
        .stat-value {
            font-size: 2em;
            font-weight: bold;
            color: #667eea;
        }
        .stat-label {
            color: #666;
            margin-top: 5px;
            font-size: 0.9em;
        }
        .improvement { color: #11998e !important; }
        .warning { color: #f39c12 !important; }
        .comparison {
            display: grid;
            grid-template-columns: 1fr auto 1fr;
            gap: 20px;
            align-items: center;
        }
        .comparison-box {
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        }
        .arrow {
            font-size: 2em;
            color: #667eea;
        }
        .actions-list {
            list-style: none;
        }
        .actions-list li {
            background: white;
            padding: 15px;
            margin-bottom: 10px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.05);
            display: flex;
            align-items: center;
            gap: 15px;
        }
        .action-icon {
            width: 40px;
            height: 40px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: bold;
        }
        .action-details { flex: 1; }
        .action-type {
            font-weight: bold;
            color: #1a1a2e;
        }
        .action-desc { color: #666; font-size: 0.9em; }
        .affected-count {
            background: #e8f5e9;
            color: #2e7d32;
            padding: 5px 12px;
            border-radius: 15px;
            font-size: 0.85em;
        }
        .quality-score {
            text-align: center;
            padding: 30px;
        }
        .score-circle {
            width: 150px;
            height: 150px;
            border-radius: 50%;
            background: conic-gradient(#11998e {{ quality_pct }}%, #e0e0e0 0%);
            display: flex;
            align-items: center;
            justify-content: center;
            margin: 0 auto;
            position: relative;
        }
        .score-inner {
            width: 120px;
            height: 120px;
            background: white;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 2em;
            font-weight: bold;
            color: #11998e;
        }
        .footer {
            text-align: center;
            padding: 20px;
            background: #f8f9fa;
            color: #666;
            font-size: 0.9em;
        }
        .data-safety {
            background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
            border: none;
            border-left: 4px solid #28a745;
        }
        .data-safety h2::before { background: #28a745; }
        @media (max-width: 600px) {
            .comparison { grid-template-columns: 1fr; }
            .arrow { transform: rotate(90deg); text-align: center; }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🧹 Data Cleaning Report</h1>
            <div class="subtitle">{{ filename }}</div>
            <div class="success-badge">✓ Cleaning Complete</div>
        </div>

        <div class="content">
            <!-- Summary Stats -->
            <div class="section">
                <h2>Summary</h2>
                <div class="stats-grid">
                    <div class="stat-card">
                        <div class="stat-value">{{ total_actions }}</div>
                        <div class="stat-label">Audit Records</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value improvement">{{ applied_actions }}</div>
                        <div class="stat-label">Applied Fixes</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value warning">{{ skipped_actions }}</div>
                        <div class="stat-label">Flagged / Not Applied</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value improvement">{{ values_fixed }}</div>
                        <div class="stat-label">Applied Rows/Cells</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value">{{ processing_time }}s</div>
                        <div class="stat-label">Processing Time</div>
                    </div>
                </div>
            </div>

            <!-- Before/After Comparison -->
            <div class="section">
                <h2>Before & After</h2>
                <div class="comparison">
                    <div class="comparison-box">
                        <h3>Original Dataset</h3>
                        <p><strong>Rows:</strong> {{ original_rows }}</p>
                        <p><strong>Columns:</strong> {{ original_cols }}</p>
                        <p><strong>Missing:</strong> {{ original_missing }}%</p>
                        <p><strong>Duplicates:</strong> {{ original_duplicates }}</p>
                    </div>
                    <div class="arrow">-></div>
                    <div class="comparison-box">
                        <h3>Cleaned Dataset</h3>
                        <p><strong>Rows:</strong> {{ cleaned_rows }}</p>
                        <p><strong>Columns:</strong> {{ cleaned_cols }}</p>
                        <p><strong>Missing:</strong> {{ cleaned_missing }}%</p>
                        <p><strong>Duplicates:</strong> {{ cleaned_duplicates }}</p>
                        {% if strict_rows %}
                        <hr style="margin: 10px 0; border: 0; border-top: 1px solid #eee;">
                        <p><strong>Strict Output:</strong> {{ strict_rows }} rows</p>
                        <p><strong>Review Output:</strong> {{ review_rows }} rows</p>
                        {% endif %}
                    </div>
                </div>
            </div>

            <!-- Quality Score -->
            <div class="section">
                <h2>Data Quality Score</h2>
                <div class="quality-score">
                    <div class="score-circle">
                        <div class="score-inner">{{ quality_score }}</div>
                    </div>
                    <p style="margin-top: 15px; color: #666;">Quality changed from {{ original_quality }} to {{ quality_score }}</p>
                </div>
            </div>

            <!-- Actions Taken -->
            <div class="section">
                <h2>Actions Performed</h2>
                <ul class="actions-list">
                {% for action in actions %}
                    <li>
                        <div class="action-icon">{{ loop.index }}</div>
                        <div class="action-details">
                            <div class="action-type">{{ action.action_type | replace('_', ' ') | title }}</div>
                            <div class="action-desc">{{ action.description }}</div>
                            <div class="action-desc">Status: {{ "applied" if action.was_applied else "flagged/not applied" }}</div>
                        </div>
                        {% if action.rows_affected > 0 %}
                        <div class="affected-count">{{ action.rows_affected }} affected</div>
                        {% endif %}
                    </li>
                {% endfor %}
                </ul>
            </div>

            <!-- Imputed Values Section -->
            {% if imputed_columns %}
            <div class="section" style="border-left-color: #17a2b8;">
                <h2 style="color: #17a2b8;">📊 Imputed Values Summary</h2>
                <p style="margin-bottom: 15px; color: #666;">
                    Missing values were filled using the configured imputation strategies recorded in the audit log.
                </p>
                <div class="stats-grid">
                {% for col, count in imputed_columns.items() %}
                    <div class="stat-card" style="border-left: 3px solid #17a2b8;">
                        <div class="stat-value" style="color: #17a2b8; font-size: 1.5em;">{{ count }}</div>
                        <div class="stat-label">{{ col }}</div>
                    </div>
                {% endfor %}
                </div>
            </div>
            {% endif %}

            <!-- Outliers Detected Section -->
            {% if outliers_flagged > 0 %}
            <div class="section" style="border-left-color: #ffc107;">
                <h2 style="color: #856404;">⚠️ Outliers Detected (Flagged Only)</h2>
                <p style="margin-bottom: 15px; color: #666;">
                    <strong>{{ outliers_flagged }}</strong> potential outliers were detected using IQR and Z-score analysis.
                    These values have been <strong>flagged for review but NOT deleted</strong> -
                    they may be valid edge cases or data entry errors.
                </p>
                <p style="color: #856404; font-style: italic;">
                    💡 Tip: Review flagged values manually to determine if they are genuine outliers or valid data points.
                </p>
            </div>
            {% endif %}

            <!-- Validation Issues Section -->
            {% if validation_issues > 0 %}
            <div class="section" style="border-left-color: #fd7e14;">
                <h2 style="color: #fd7e14;">🔍 Data Validation Findings</h2>
                <p style="margin-bottom: 15px; color: #666;">
                    <strong>{{ validation_issues }}</strong> data quality issues were detected during validation.
                    These include range violations, date logic issues, and consistency problems.
                    Strict outputs may exclude unresolved rows while review outputs retain them for inspection.
                </p>
            </div>
            {% endif %}

            <!-- Report Self Check -->
            <div class="section" style="border-left-color: #6c757d;">
                <h2 style="color: #495057;">Report Self Check</h2>
                <p><strong>Audit records counted:</strong> {{ self_check.audit_records_match }}</p>
                <p><strong>Strict + review rows match cleaned rows:</strong> {{ self_check.export_rows_match }}</p>
            </div>

            <!-- Data Safety Confirmation -->
            <div class="section data-safety">
                <h2>✅ Data Safety Confirmation</h2>
                <p style="font-size: 1.1em; margin-bottom: 15px;">
                    <strong>Source files are unchanged. Review retained values and reconcile the complete cleaned table before business use.</strong>
                </p>
                <p>Applied fixes, suggested fixes, review routing, and strict-output exclusions are reported separately.</p>
            </div>
        </div>

        <div class="footer">
            <p>Generated by Hybrid Intelligent Dataset Cleaner</p>
            <p>{{ timestamp }}</p>
        </div>
    </div>
</body>
</html>
"""


# ============================================================================
# REPORT GENERATOR
# ============================================================================
class ReportGenerator:
    """
    Generates human-readable cleaning reports.
    Outputs both TXT and HTML formats.
    """

    def __init__(self, output_dir: Optional[Path] = None):
        """
        Initialize the report generator.

        Args:
            output_dir: Directory for output reports
        """
        self.logger = get_logger()
        self.output_dir = output_dir or REPORTS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _build_audit_summary(self, actions: List[CleaningAction]) -> Dict[str, int]:
        """Summarize report counts from the audit log only."""
        applied = [a for a in actions if getattr(a, "was_applied", True)]
        not_applied = [a for a in actions if not getattr(a, "was_applied", True)]
        return {
            "total_actions": len(actions),
            "applied_actions": len(applied),
            "not_applied_actions": len(not_applied),
            "applied_rows_affected": int(
                sum(getattr(a, "rows_affected", 0) for a in applied)
            ),
            "not_applied_rows_affected": int(
                sum(getattr(a, "rows_affected", 0) for a in not_applied)
            ),
        }

    def _build_report_self_check(
        self,
        cleaned_profile: DatasetProfile,
        actions: List[CleaningAction],
        audit_summary: Dict[str, int],
        strict_rows: Optional[int] = None,
        review_rows: Optional[int] = None,
    ) -> Dict[str, object]:
        """Build simple reconciliation checks for report accuracy."""
        if strict_rows is None or review_rows is None:
            export_rows_match: Optional[bool] = None
        else:
            export_rows_match = (strict_rows + review_rows) == cleaned_profile.rows

        return {
            "audit_records_match": audit_summary["total_actions"] == len(actions),
            "export_rows_match": export_rows_match,
        }

    def generate_report(
        self,
        original_profile: DatasetProfile,
        cleaned_profile: DatasetProfile,
        actions: List[CleaningAction],
        output_name: str = "cleaning_report",
        processing_time: float = 0.0,
        imputed_columns: Optional[Dict[str, int]] = None,
        outliers_flagged: int = 0,
        validation_issues: int = 0,
        strict_rows: Optional[int] = None,
        review_rows: Optional[int] = None,
        report_formats: Optional[List[str]] = None,
        load_diagnostics: Optional[Any] = None,
        pipeline_safety: Optional[Any] = None,
    ) -> Optional[Path]:
        """
        Generate selected cleaning report formats.

        Args:
            original_profile: Profile of original dataset
            cleaned_profile: Profile of cleaned dataset
            actions: List of cleaning actions performed
            output_name: Base name for output files
            processing_time: Processing time in seconds
            imputed_columns: Dict of column names to imputed counts
            outliers_flagged: Number of outliers flagged
            validation_issues: Number of validation issues found
            strict_rows: Rows in the strict output file
            review_rows: Rows in the review output file
            report_formats: Formats to write. Defaults to txt/html/json for
                backwards compatibility.

        Returns:
            Path to the HTML report when generated, otherwise None
        """
        self.logger.info("[bold cyan]Report Generator:[/] Creating reports")
        selected_formats = {
            str(fmt).lower().strip().lstrip(".")
            for fmt in (
                ["txt", "html", "json"] if report_formats is None else report_formats
            )
        }

        if not selected_formats:
            self.logger.info("  No report formats selected")
            return None

        invalid_formats = selected_formats - {"txt", "html", "json"}
        if invalid_formats:
            raise ValueError(
                f"Unsupported report format(s): {', '.join(sorted(invalid_formats))}"
            )

        html_path = None

        if "txt" in selected_formats:
            txt_path = self.output_dir / f"{output_name}_report.txt"
            self._generate_txt_report(
                original_profile,
                cleaned_profile,
                actions,
                txt_path,
                processing_time,
                imputed_columns,
                outliers_flagged,
                validation_issues,
                strict_rows,
                review_rows,
                load_diagnostics,
                pipeline_safety,
            )
            self.logger.info(f"  TXT report: {txt_path}")

        if "html" in selected_formats:
            html_path = self.output_dir / f"{output_name}_report.html"
            self._generate_html_report(
                original_profile,
                cleaned_profile,
                actions,
                html_path,
                processing_time,
                imputed_columns,
                outliers_flagged,
                validation_issues,
                strict_rows,
                review_rows,
                load_diagnostics,
                pipeline_safety,
            )
            self.logger.info(f"  HTML report: {html_path}")

        if "json" in selected_formats:
            json_path = self.output_dir / f"{output_name}_report.json"
            self._generate_json_report(
                original_profile,
                cleaned_profile,
                actions,
                json_path,
                processing_time,
                imputed_columns,
                outliers_flagged,
                validation_issues,
                strict_rows,
                review_rows,
                load_diagnostics,
                pipeline_safety,
            )
            self.logger.info(f"  JSON report: {json_path}")

        return html_path

    def _build_ingestion_summary(
        self, load_diagnostics: Optional[Any]
    ) -> Optional[Dict[str, Any]]:
        """Build an honest ingestion-provenance dict from LoadDiagnostics."""
        if load_diagnostics is None:
            return None
        d = load_diagnostics
        return {
            "file": getattr(d, "file_path", None),
            "encoding_used": getattr(d, "encoding_used", None),
            "encoding_confidence": getattr(d, "encoding_confidence", None),
            "encoding_fallback_used": getattr(d, "encoding_fallback_used", False),
            "delimiter_used": getattr(d, "delimiter_used", None),
            "delimiter_confidence": getattr(d, "delimiter_confidence", None),
            "parser_engine": getattr(d, "parser_engine", None),
            "total_source_lines": getattr(d, "total_lines", None),
            "parsed_rows": getattr(d, "parsed_rows", None),
            "recovered_rows": getattr(d, "recovered_rows", 0),
            "skipped_rows": getattr(d, "skipped_rows", 0),
            "had_nul_bytes": getattr(d, "had_nul_bytes", False),
            "control_bytes_stripped": getattr(d, "control_bytes_stripped", 0),
            "recovery_used": getattr(d, "recovery_used", False),
            "failure_class": getattr(d, "failure_class", None),
            "status": "clean"
            if not getattr(d, "recovery_used", False)
            and getattr(d, "failure_class", None) is None
            else ("failed" if getattr(d, "failure_class", None) else "recovered"),
            "notes": list(getattr(d, "notes", []) or []),
        }

    def _build_safety_summary(
        self, pipeline_safety: Optional[Any]
    ) -> Optional[Dict[str, Any]]:
        """Build a safety-check summary dict from PipelineSafetyResult."""
        if pipeline_safety is None:
            return None
        return {
            "passed": getattr(pipeline_safety, "passed", None),
            "checks_run": list(getattr(pipeline_safety, "checks_run", []) or []),
            "violations": [
                {
                    "check": v.check,
                    "severity": v.severity,
                    "message": v.message,
                    "details": v.details,
                }
                for v in getattr(pipeline_safety, "violations", []) or []
            ],
        }

    def generate_markdown_report(
        self, result: Any, output_name: Optional[str] = None
    ) -> Path:
        """
        Generate a Markdown report from a CleaningResult-like object.

        This keeps GUI, CLI, and batch report generation wired through the
        shared reporting layer instead of each caller owning its own format.
        """
        if output_name is None:
            source_file = Path(getattr(result, "original_file", "cleaning"))
            output_name = source_file.stem

        report_name = (
            output_name if output_name.endswith("_report") else f"{output_name}_report"
        )
        return generate_markdown_report_from_result(
            result, self.output_dir / f"{report_name}.md"
        )

    def _generate_txt_report(
        self,
        original_profile: DatasetProfile,
        cleaned_profile: DatasetProfile,
        actions: List[CleaningAction],
        output_path: Path,
        processing_time: float,
        imputed_columns: Optional[Dict[str, int]] = None,
        outliers_flagged: int = 0,
        validation_issues: int = 0,
        strict_rows: Optional[int] = None,
        review_rows: Optional[int] = None,
        load_diagnostics: Optional[Any] = None,
        pipeline_safety: Optional[Any] = None,
    ):
        """Generate plain text report."""
        audit_summary = self._build_audit_summary(actions)
        self_check = self._build_report_self_check(
            cleaned_profile, actions, audit_summary, strict_rows, review_rows
        )
        ingestion_summary = self._build_ingestion_summary(load_diagnostics)
        safety_summary = self._build_safety_summary(pipeline_safety)
        lines = []

        # Header
        lines.append("=" * 70)
        lines.append("           HYBRID INTELLIGENT DATASET CLEANER - REPORT")
        lines.append("=" * 70)
        lines.append("")
        lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"Source File: {original_profile.filename}")
        lines.append(f"Processing Time: {processing_time:.2f} seconds")
        lines.append("")

        # Summary
        lines.append("-" * 70)
        lines.append("SUMMARY")
        lines.append("-" * 70)
        lines.append(f"  Audit Records: {audit_summary['total_actions']}")
        lines.append(f"  Applied Fixes: {audit_summary['applied_actions']}")
        lines.append(f"  Flagged / Not Applied: {audit_summary['not_applied_actions']}")
        lines.append(f"  Rows: {original_profile.rows:,} -> {cleaned_profile.rows:,}")
        if strict_rows is not None:
            lines.append(f"  Strict Output Rows: {strict_rows:,}")
            lines.append(f"  Review Output Rows: {review_rows:,}")
        lines.append(
            f"  Columns: {original_profile.columns} -> {cleaned_profile.columns}"
        )
        lines.append("")

        # Before/After
        lines.append("-" * 70)
        lines.append("ORIGINAL DATASET")
        lines.append("-" * 70)
        lines.append(f"  Rows: {original_profile.rows:,}")
        lines.append(f"  Columns: {original_profile.columns}")
        lines.append(f"  Missing Values: {original_profile.total_missing_pct}%")
        lines.append(f"  Duplicate Rows: {original_profile.duplicate_rows}")
        lines.append(f"  Quality Score: {original_profile.overall_quality_score}/100")
        lines.append("")

        lines.append("-" * 70)
        lines.append("CLEANED DATASET")
        lines.append("-" * 70)
        lines.append(f"  Rows: {cleaned_profile.rows:,}")
        lines.append(f"  Columns: {cleaned_profile.columns}")
        lines.append(f"  Missing Values: {cleaned_profile.total_missing_pct}%")
        lines.append(f"  Duplicate Rows: {cleaned_profile.duplicate_rows}")
        lines.append(f"  Quality Score: {cleaned_profile.overall_quality_score}/100")
        lines.append("")

        # Actions
        lines.append("-" * 70)
        lines.append("ACTIONS PERFORMED")
        lines.append("-" * 70)

        for i, action in enumerate(actions, 1):
            status = (
                "applied"
                if getattr(action, "was_applied", True)
                else "flagged/not applied"
            )
            lines.append(
                f"  {i}. [{action.action_type}] {action.description} ({status})"
            )
            if action.rows_affected > 0:
                lines.append(f"     -> Affected: {action.rows_affected} item(s)")

        lines.append("")

        # Report self-check
        lines.append("-" * 70)
        lines.append("REPORT SELF CHECK")
        lines.append("-" * 70)
        lines.append(f"  Audit records counted: {self_check['audit_records_match']}")
        lines.append(
            f"  Strict + review rows match cleaned rows: {self_check['export_rows_match']}"
        )
        lines.append("")

        # Ingestion provenance (evidence-based, from the loader)
        if ingestion_summary is not None:
            lines.append("-" * 70)
            lines.append("INGESTION & SCHEMA RECOVERY")
            lines.append("-" * 70)
            lines.append(f"  Status: {ingestion_summary['status']}")
            lines.append(
                f"  Encoding: {ingestion_summary['encoding_used']} "
                f"(confidence {ingestion_summary['encoding_confidence']})"
            )
            lines.append(
                f"  Delimiter: {ingestion_summary['delimiter_used']!r} "
                f"(confidence {ingestion_summary['delimiter_confidence']})"
            )
            lines.append(f"  Parser engine: {ingestion_summary['parser_engine']}")
            lines.append(
                f"  Source lines -> parsed rows: "
                f"{ingestion_summary['total_source_lines']} -> {ingestion_summary['parsed_rows']}"
            )
            lines.append(
                f"  Recovered rows: {ingestion_summary['recovered_rows']}, "
                f"skipped malformed lines: {ingestion_summary['skipped_rows']}"
            )
            if ingestion_summary["had_nul_bytes"]:
                lines.append(
                    f"  NUL/control bytes stripped: {ingestion_summary['control_bytes_stripped']}"
                )
            if ingestion_summary["failure_class"]:
                lines.append(f"  Failure class: {ingestion_summary['failure_class']}")
            for note in ingestion_summary["notes"]:
                lines.append(f"    - {note}")
            lines.append("")

        # Pipeline safety reconciliation
        if safety_summary is not None:
            lines.append("-" * 70)
            lines.append("PIPELINE SAFETY CHECKS")
            lines.append("-" * 70)
            lines.append(f"  Passed: {safety_summary['passed']}")
            lines.append(f"  Checks run: {', '.join(safety_summary['checks_run'])}")
            if safety_summary["violations"]:
                for v in safety_summary["violations"]:
                    lines.append(
                        f"    [{v['severity'].upper()}] {v['check']}: {v['message']}"
                    )
            else:
                lines.append("  No safety violations detected.")
            lines.append("")

        # Data Safety
        lines.append("-" * 70)
        lines.append("DATA SAFETY CONFIRMATION")
        lines.append("-" * 70)
        lines.append("")
        lines.append("  Original risky values are preserved through audit records")
        lines.append("  and review routing where rows are excluded from strict output.")
        lines.append("")
        lines.append("  Applied fixes, suggested fixes, review routing, and")
        lines.append("  strict-output exclusions are reported separately.")
        lines.append("")

        # Footer
        lines.append("=" * 70)
        lines.append("          End of Report - Hybrid Intelligent Dataset Cleaner")
        lines.append("=" * 70)

        # Write file
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    def _generate_html_report(
        self,
        original_profile: DatasetProfile,
        cleaned_profile: DatasetProfile,
        actions: List[CleaningAction],
        output_path: Path,
        processing_time: float,
        imputed_columns: Optional[Dict[str, int]] = None,
        outliers_flagged: int = 0,
        validation_issues: int = 0,
        strict_rows: Optional[int] = None,
        review_rows: Optional[int] = None,
        load_diagnostics: Optional[Any] = None,
        pipeline_safety: Optional[Any] = None,
    ):
        """Generate HTML report."""
        template = Environment(autoescape=True).from_string(HTML_TEMPLATE)

        audit_summary = self._build_audit_summary(actions)
        self_check = self._build_report_self_check(
            cleaned_profile, actions, audit_summary, strict_rows, review_rows
        )
        ingestion_summary = self._build_ingestion_summary(load_diagnostics)
        safety_summary = self._build_safety_summary(pipeline_safety)
        values_fixed = audit_summary["applied_rows_affected"]

        html_content = template.render(
            filename=original_profile.filename,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            total_actions=audit_summary["total_actions"],
            applied_actions=audit_summary["applied_actions"],
            skipped_actions=audit_summary["not_applied_actions"],
            rows_cleaned=max(original_profile.rows - cleaned_profile.rows, 0),
            values_fixed=values_fixed,
            processing_time=round(processing_time, 2),
            original_rows=f"{original_profile.rows:,}",
            original_cols=original_profile.columns,
            original_missing=original_profile.total_missing_pct,
            original_duplicates=original_profile.duplicate_rows,
            cleaned_rows=f"{cleaned_profile.rows:,}",
            cleaned_cols=cleaned_profile.columns,
            cleaned_missing=cleaned_profile.total_missing_pct,
            cleaned_duplicates=cleaned_profile.duplicate_rows,
            original_quality=original_profile.overall_quality_score,
            quality_score=cleaned_profile.overall_quality_score,
            quality_pct=cleaned_profile.overall_quality_score,
            actions=actions,
            imputed_columns=imputed_columns or {},
            outliers_flagged=outliers_flagged,
            validation_issues=validation_issues,
            self_check=self_check,
            strict_rows=f"{strict_rows:,}" if strict_rows is not None else None,
            review_rows=f"{review_rows:,}" if review_rows is not None else None,
        )

        # Inject evidence-based ingestion + safety section (no template edits needed)
        extra_html = self._render_diagnostics_html(ingestion_summary, safety_summary)
        if extra_html:
            if "</body>" in html_content:
                html_content = html_content.replace(
                    "</body>", extra_html + "\n</body>", 1
                )
            else:
                html_content += extra_html

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)

    def _render_diagnostics_html(
        self,
        ingestion_summary: Optional[Dict[str, Any]],
        safety_summary: Optional[Dict[str, Any]],
    ) -> str:
        """Render the ingestion-provenance and safety-check HTML block."""
        from html import escape

        if ingestion_summary is None and safety_summary is None:
            return ""

        parts: List[str] = [
            '<section style="max-width:1100px;margin:24px auto;padding:20px 28px;'
            "background:#fff;border-radius:12px;box-shadow:0 2px 8px rgba(0,0,0,0.08);"
            'font-family:Segoe UI,Arial,sans-serif;">'
        ]

        if ingestion_summary is not None:
            i = ingestion_summary
            status = escape(str(i["status"]))
            color = {
                "clean": "#2e7d32",
                "recovered": "#ef6c00",
                "failed": "#c62828",
            }.get(i["status"], "#555")
            parts.append(
                f'<h2 style="color:#333;">Ingestion &amp; Schema Recovery '
                f'<span style="color:{color};">[{status}]</span></h2>'
            )
            parts.append(
                '<table style="width:100%;border-collapse:collapse;font-size:14px;">'
            )
            rows = [
                (
                    "Encoding",
                    f"{i['encoding_used']} (confidence {i['encoding_confidence']})",
                ),
                (
                    "Delimiter",
                    f"{i['delimiter_used']!r} (confidence {i['delimiter_confidence']})",
                ),
                ("Parser engine", i["parser_engine"]),
                (
                    "Source lines &rarr; parsed rows",
                    f"{i['total_source_lines']} &rarr; {i['parsed_rows']}",
                ),
                ("Recovered rows", i["recovered_rows"]),
                ("Skipped malformed lines", i["skipped_rows"]),
                ("NUL/control bytes stripped", i["control_bytes_stripped"]),
                ("Failure class", i["failure_class"] if i["failure_class"] else "none"),
            ]
            for label, value in rows:
                parts.append(
                    f'<tr><td style="padding:4px 8px;color:#666;border-bottom:1px solid #eee;">'
                    f'{label}</td><td style="padding:4px 8px;border-bottom:1px solid #eee;">'
                    f"{escape(str(value))}</td></tr>"
                )
            parts.append("</table>")
            if i["notes"]:
                parts.append('<ul style="font-size:13px;color:#555;">')
                for note in i["notes"]:
                    parts.append(f"<li>{escape(str(note))}</li>")
                parts.append("</ul>")

        if safety_summary is not None:
            passed = safety_summary["passed"]
            color = "#2e7d32" if passed else "#c62828"
            label = "PASSED" if passed else "VIOLATIONS FOUND"
            parts.append(
                f'<h2 style="color:#333;margin-top:20px;">Pipeline Safety Checks '
                f'<span style="color:{color};">[{label}]</span></h2>'
            )
            parts.append(
                f'<p style="font-size:13px;color:#666;">Checks run: '
                f"{escape(', '.join(safety_summary['checks_run']))}</p>"
            )
            if safety_summary["violations"]:
                parts.append('<ul style="font-size:14px;">')
                for v in safety_summary["violations"]:
                    vcolor = "#c62828" if v["severity"] == "error" else "#ef6c00"
                    parts.append(
                        f'<li style="color:{vcolor};"><strong>[{escape(v["severity"].upper())}]</strong> '
                        f"{escape(v['check'])}: {escape(v['message'])}</li>"
                    )
                parts.append("</ul>")
            else:
                parts.append(
                    '<p style="color:#2e7d32;">No safety violations detected.</p>'
                )

        parts.append("</section>")
        return "\n".join(parts)

    def _generate_json_report(
        self,
        original_profile: DatasetProfile,
        cleaned_profile: DatasetProfile,
        actions: List[CleaningAction],
        output_path: Path,
        processing_time: float,
        imputed_columns: Optional[Dict[str, int]] = None,
        outliers_flagged: int = 0,
        validation_issues: int = 0,
        strict_rows: Optional[int] = None,
        review_rows: Optional[int] = None,
        load_diagnostics: Optional[Any] = None,
        pipeline_safety: Optional[Any] = None,
    ):
        """Generate JSON report for SaaS integration."""
        audit_summary = self._build_audit_summary(actions)
        self_check = self._build_report_self_check(
            cleaned_profile, actions, audit_summary, strict_rows, review_rows
        )
        ingestion_summary = self._build_ingestion_summary(load_diagnostics)
        safety_summary = self._build_safety_summary(pipeline_safety)

        # Serialize actions using full audit-log schema
        serialized_actions = []
        for a in actions:
            action_dict = {
                "operation_id": getattr(
                    a, "operation_id", getattr(a, "action_type", "")
                ),
                "operation_name": getattr(a, "operation_name", ""),
                "category": getattr(a, "category", ""),
                "column": getattr(a, "column", None),
                "row_index": getattr(a, "row_index", None),
                "old_value": str(
                    getattr(a, "old_value", getattr(a, "before_sample", None))
                )[:80]
                if getattr(a, "old_value", getattr(a, "before_sample", None))
                is not None
                else None,
                "new_value": str(
                    getattr(a, "new_value", getattr(a, "after_sample", None))
                )[:80]
                if getattr(a, "new_value", getattr(a, "after_sample", None)) is not None
                else None,
                "reason": getattr(a, "reason", getattr(a, "description", "")),
                "confidence": getattr(a, "confidence", 1.0),
                "severity": getattr(a, "severity", getattr(a, "risk_level", "low")),
                "was_applied": getattr(a, "was_applied", True),
                "is_reversible": getattr(a, "is_reversible", False),
                "timestamp": getattr(a, "timestamp", ""),
                "rows_affected": getattr(a, "rows_affected", 0),
                "description": getattr(a, "description", ""),
            }
            serialized_actions.append(action_dict)

        data = {
            "metadata": {
                "filename": original_profile.filename,
                "timestamp": datetime.now().isoformat(),
                "processing_time_sec": round(processing_time, 2),
            },
            "summary": {
                "total_actions": audit_summary["total_actions"],
                "applied_actions": audit_summary["applied_actions"],
                "not_applied_actions": audit_summary["not_applied_actions"],
                "rows_cleaned": max(original_profile.rows - cleaned_profile.rows, 0),
                "values_fixed": audit_summary["applied_rows_affected"],
                "strict_rows": strict_rows,
                "review_rows": review_rows,
            },
            "audit_summary": audit_summary,
            "report_self_check": self_check,
            "ingestion": ingestion_summary,
            "pipeline_safety": safety_summary,
            "original_profile": {
                "rows": original_profile.rows,
                "columns": original_profile.columns,
                "missing_pct": original_profile.total_missing_pct,
                "duplicate_rows": original_profile.duplicate_rows,
                "quality_score": original_profile.overall_quality_score,
                "quality_score_breakdown": original_profile.quality_score_breakdown,
            },
            "cleaned_profile": {
                "rows": cleaned_profile.rows,
                "columns": cleaned_profile.columns,
                "missing_pct": cleaned_profile.total_missing_pct,
                "duplicate_rows": cleaned_profile.duplicate_rows,
                "quality_score": cleaned_profile.overall_quality_score,
                "quality_score_breakdown": cleaned_profile.quality_score_breakdown,
            },
            "actions": serialized_actions,
            "statistics": {
                "imputed_columns": imputed_columns or {},
                "outliers_flagged": outliers_flagged,
                "validation_issues": validation_issues,
            },
        }

        with open(output_path, "w", encoding="utf-8") as f:
            # allow_nan=False would raise error, which is better than invalid JSON
            # But better to replace NaNs with None first if they somehow leaked
            def clean_json_types(obj):
                import numpy as np

                if isinstance(obj, dict):
                    return {k: clean_json_types(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [clean_json_types(x) for x in obj]
                elif isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
                    return int(obj)
                elif isinstance(obj, (np.float64, np.float32, np.float16)):
                    # Handle NaN
                    if not np.isfinite(obj):
                        return None
                    return float(obj)
                elif isinstance(obj, float) and (
                    not math.isfinite(obj)
                ):  # NaN check for standard float
                    return None
                elif isinstance(obj, (pd.Timestamp, datetime)):
                    return obj.isoformat()
                elif obj is pd.NA or obj is pd.NaT:
                    return None
                elif isinstance(obj, np.bool_):
                    return bool(obj)
                return obj

            json.dump(
                clean_json_types(data), f, indent=2, allow_nan=False, ensure_ascii=False
            )


def generate_cleaning_report(
    original_profile: DatasetProfile,
    cleaned_profile: DatasetProfile,
    actions: List[CleaningAction],
    output_name: str = "cleaning_report",
) -> Path:
    """
    Convenience function to generate a cleaning report.

    Args:
        original_profile: Original dataset profile
        cleaned_profile: Cleaned dataset profile
        actions: List of cleaning actions
        output_name: Base name for output

    Returns:
        Path to the HTML report
    """
    generator = ReportGenerator()
    return generator.generate_report(
        original_profile, cleaned_profile, actions, output_name
    )


def generate_markdown_report_from_result(result: Any, output_path: Path) -> Path:
    """Generate a Markdown cleaning report from a CleaningResult-like object."""
    md_path = output_path.with_suffix(".md")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def metric(name: str, default: Any = 0) -> Any:
        return getattr(result, name, default)

    def append_path(lines: List[str], label: str, path: Optional[Path]) -> None:
        if path:
            lines.append(f"- **{label}:** `{path}`")

    lines: List[str] = [
        "# CleanIq - Data Cleaning Report",
        "",
        f"**Generated:** {now}  ",
        f"**File:** `{Path(metric('original_file', 'dataset')).name}`  ",
        f"**Processing Time:** {float(metric('processing_time_seconds', 0.0)):.2f}s  ",
        "",
        "---",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Status | {'Success' if metric('success', False) else 'Failed'} |",
        f"| Rows Removed | {int(metric('rows_removed', 0)):,} |",
        f"| Columns Removed | {int(metric('columns_removed', 0)):,} |",
        f"| Values Imputed | {int(metric('values_imputed', 0)):,} |",
        f"| Anomalies Flagged | {int(metric('anomalies_flagged', 0)):,} |",
        f"| Validation Issues | {int(metric('validation_issues', 0)):,} |",
        "",
    ]

    original_profile = metric("original_profile", None)
    cleaned_profile = metric("cleaned_profile", None)
    if original_profile and cleaned_profile:
        original_quality = getattr(original_profile, "overall_quality_score", 0.0)
        cleaned_quality = getattr(cleaned_profile, "overall_quality_score", 0.0)
        lines += [
            "## Dataset Comparison",
            "",
            "| | Original | Cleaned |",
            "|--|---------|---------|",
            f"| Rows | {original_profile.rows:,} | {cleaned_profile.rows:,} |",
            f"| Columns | {original_profile.columns} | {cleaned_profile.columns} |",
            f"| Missing Values | {getattr(original_profile, 'total_missing_pct', 0):.2f}% | {getattr(cleaned_profile, 'total_missing_pct', 0):.2f}% |",
            f"| Duplicate Rows | {original_profile.duplicate_rows:,} | {cleaned_profile.duplicate_rows:,} |",
            f"| Quality Score | {original_quality:.1f}/100 | {cleaned_quality:.1f}/100 |",
            "",
        ]

    actions_summary = metric("actions_summary", {})
    if actions_summary:
        lines += [
            "## Actions Performed",
            "",
            "| Action Type | Count |",
            "|-------------|-------|",
        ]
        for action, count in sorted(actions_summary.items()):
            lines.append(f"| {action.replace('_', ' ').title()} | {count} |")
        lines.append("")

    imputed_columns = metric("imputed_columns", {})
    if imputed_columns:
        lines += [
            "## Imputed Columns",
            "",
            "| Column | Values Imputed |",
            "|--------|---------------|",
        ]
        for col, count in imputed_columns.items():
            lines.append(f"| `{col}` | {count:,} |")
        lines.append("")

    lines += [
        "## Output Files",
        "",
    ]
    append_path(lines, "CSV", metric("cleaned_csv_path", None))
    append_path(lines, "Excel", metric("cleaned_excel_path", None))
    append_path(lines, "Strict CSV", metric("strict_csv_path", None))
    append_path(lines, "Review CSV", metric("review_csv_path", None))
    append_path(lines, "HTML Report", metric("report_path", None))
    lines += [
        "",
        "---",
        "*Report generated by CleanIq - Hybrid Intelligent Dataset Cleaner*",
    ]

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path
