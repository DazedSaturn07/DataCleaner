"""
Report Generator for the Hybrid Intelligent Dataset Cleaner.
Generates human-readable cleaning reports in TXT and HTML formats.
"""

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import datetime
import json
import math
from urllib.parse import quote

from jinja2 import Environment
import pandas as pd

from .utils import get_logger, REPORTS_DIR
from .profiler import DatasetProfile
from .rule_engine import CleaningAction


# ============================================================================
# HTML REPORT TEMPLATE
# ============================================================================
HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cleaning report · {{ filename }}</title>
<style>
    :root {
        color: #182921; background: #f1f3ef; font: 16px/1.55 "Segoe UI", sans-serif;
        --ink: #182921; --muted: #46554d; --accent: #155840; --rule: #cdd6ce;
        --paper: #fff; --review: #77420a;
    }
    * { box-sizing: border-box; }
    body { margin: 0; padding: clamp(12px, 4vw, 56px); }
    main { max-width: 980px; margin: auto; padding: clamp(18px, 5vw, 60px);
           background: var(--paper); border-top: 6px solid var(--accent); }
    header { padding-bottom: 24px; border-bottom: 1px solid var(--rule); }
    .brand { color: var(--accent); font-weight: 700; letter-spacing: .08em; }
    h1, h2 { font-family: Georgia, serif; line-height: 1.14; font-weight: 600; }
    h1 { font-size: clamp(2.2rem, 6vw, 3.6rem); margin: 12px 0 4px; }
    h2 { font-size: 1.6rem; margin: 0 0 12px; }
    p { margin: 0 0 10px; }
    .source { color: var(--muted); overflow-wrap: anywhere; }
    .meta { color: var(--muted); font-size: .875rem; margin-bottom: 0; }
    section { padding: 24px 0; border-bottom: 1px solid var(--rule); }
    .counts { display: flex; flex-wrap: wrap; gap: 12px 38px; margin: 0 0 14px; }
    .counts div { min-width: 130px; }
    .counts dt { color: var(--muted); font-size: .875rem; }
    .counts dd { font: 600 2.25rem/1.1 Georgia, serif; margin: 4px 0 0; }
    .pending { color: var(--review); }
    .note { border-left: 3px solid var(--accent); padding: 6px 12px; margin: 12px 0 0; }
    table { width: 100%; border-collapse: collapse; font-size: .92rem; }
    caption { text-align: left; color: var(--muted); padding: 0 0 8px; }
    th, td { text-align: left; vertical-align: top; padding: 8px 10px; overflow-wrap: anywhere;
             border-bottom: 1px solid var(--rule); }
    thead th { background: #edf3ed; }
    .number { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
    a { color: var(--accent); overflow-wrap: anywhere; }
    ul { padding-left: 1.2rem; margin: 8px 0 0; }
    details { margin-top: 14px; }
    summary { cursor: pointer; font-weight: 600; }
    footer { padding-top: 18px; color: var(--muted); font-size: .875rem; }
    @media (max-width: 530px) {
        th, td { padding: 6px; }
        .counts { gap: 14px 24px; }
    }
    @media print {
        :root, main { background: #fff; }
        body, main { padding: 0; }
        main { max-width: none; }
        thead { display: table-header-group; }
        tr { break-inside: avoid; }
        h2 { break-after: avoid; }
    }
</style>
</head>
<body>
<main>
<header>
    <div class="brand">CleanIq</div>
    <h1>Cleaning report</h1>
    <p class="source">{{ filename }}</p>
    <p class="meta">{{ timestamp }} · {{ "%.2f"|format(processing_time) }} seconds</p>
</header>
<section aria-labelledby="outcome">
    <h2 id="outcome">Row disposition</h2>
    <dl class="counts">
        <div><dt>Input rows</dt><dd>{{ before.rows|countfmt }}</dd></div>
        <div><dt>Prepared rows</dt><dd>{{ after.rows|countfmt }}</dd></div>
        {% if strict_rows is not none %}
        <div><dt>Passed configured checks</dt><dd>{{ strict_rows|countfmt }}</dd></div>
        <div{% if review_rows %} class="pending"{% endif %}><dt>Need review</dt><dd>{{ review_rows|countfmt }}</dd></div>
        {% endif %}
    </dl>
    {% if before.rows != after.rows %}
    <p>Preparation changed the row count by {{ (after.rows - before.rows)|countfmt }}. See the audit below.</p>
    {% endif %}
    {% if excluded_rows %}
    <p class="note"><strong>{{ excluded_rows|countfmt }} {{ "row" if excluded_rows == 1 else "rows" }} excluded</strong> by the selected rule.
        The cleaned export contains {{ (after.rows - excluded_rows)|countfmt }} rows.
        {% if "review_csv" in files or "review_excel" in files %}Excluded rows are included in the review export.{% endif %}
    </p>
    {% endif %}
    {% if review_rows %}
    <p class="note">{% if "review_csv" in files or "review_excel" in files %}Inspect the review export before using these rows.
        {% else %}To save the rows flagged for review separately, select accepted and review partitions when preparing the file.{% endif %}</p>
    {% endif %}
</section>
{% if review_reasons %}
<section aria-labelledby="review">
    <h2 id="review">Why rows need review</h2>
    <table>
        <caption>Most frequent reasons. A row can have more than one reason.</caption>
        <thead><tr><th scope="col">Reason</th><th scope="col" class="number">Rows</th></tr></thead>
        <tbody>{% for reason, rows in review_reasons %}
        <tr><th scope="row">{{ reason }}</th><td class="number">{{ rows|countfmt }}</td></tr>
        {% endfor %}</tbody>
    </table>
</section>
{% endif %}
{% if files %}
<section aria-labelledby="exports">
    <h2 id="exports">Files written</h2>
    <ul>{% for label, name, href in file_links %}<li>{{ label }} · <a href="{{ href }}">{{ name }}</a></li>{% endfor %}</ul>
</section>
{% endif %}
<section aria-labelledby="audit">
    <h2 id="audit">Cleaning audit</h2>
    <p>{{ applied_actions|countfmt }} applied audit records · {{ skipped_actions|countfmt }} review or advisory records</p>
    {% if derived_totals %}<p>{{ derived_totals|countfmt }} missing sales totals calculated.</p>{% endif %}
    {% if action_groups %}
    <table>
        <caption>Audit record counts by operation</caption>
        <thead><tr><th scope="col">Operation</th><th scope="col">Column</th><th scope="col">Status</th>
        <th scope="col" class="number">Records</th><th scope="col">Detail</th></tr></thead>
        <tbody>{% for name, column, applied, reason, records in action_groups %}
        <tr><th scope="row">{{ name }}</th><td>{{ column or "—" }}</td>
        <td>{{ "Applied" if applied else "Recorded for review" }}</td>
        <td class="number">{{ records|countfmt }}</td><td>{{ reason }}</td></tr>
        {% endfor %}</tbody>
    </table>
    {% else %}<p>No cleaning actions were recorded.</p>{% endif %}
    {% if imputed_columns %}
    <details><summary>Estimated values</summary><ul>
        {% for column, count in imputed_columns.items() %}<li>{{ column }} · {{ count|countfmt }} estimates</li>{% endfor %}
    </ul></details>
    {% endif %}
</section>
<section aria-labelledby="profile">
    <h2 id="profile">Before and after</h2>
    <table>
        <thead><tr><th scope="col">Metric</th><th scope="col" class="number">Input</th><th scope="col" class="number">Prepared</th></tr></thead>
        <tbody>
        <tr><th scope="row">Columns</th><td class="number">{{ before.columns|countfmt }}</td><td class="number">{{ after.columns|countfmt }}</td></tr>
        <tr><th scope="row">Missing cells</th><td class="number">{{ before.total_missing_pct }}%</td><td class="number">{{ after.total_missing_pct }}%</td></tr>
        <tr><th scope="row">Exact duplicate rows</th><td class="number">{{ before.duplicate_rows|countfmt }}</td><td class="number">{{ after.duplicate_rows|countfmt }}</td></tr>
        </tbody>
    </table>
</section>
<section aria-labelledby="checks">
    <h2 id="checks">Verification</h2>
    {% if self_check.export_rows_match is not none %}
    <p>Row reconciliation · {{ "Passed" if self_check.export_rows_match else "Mismatch" }}</p>
    {% endif %}
    {% if safety %}
    <p>Pipeline safety · {% if safety.passed is none %}Unavailable{% elif safety.passed %}Passed{% else %}Review checks{% endif %}</p>
    {% endif %}
    {% if ingestion or safety %}
    <details><summary>Ingestion and pipeline details</summary>
        {% if ingestion %}
        <dl>
            <dt>Parser</dt><dd>{{ ingestion.parser_engine or "Unavailable" }} · {{ ingestion.status }}</dd>
            <dt>Encoding</dt><dd>{{ ingestion.encoding_used or "Unavailable" }}</dd>
            <dt>Source rows skipped</dt><dd>{{ ingestion.skipped_rows|countfmt }}</dd>
        </dl>
        {% if ingestion.notes %}<ul>{% for note in ingestion.notes %}<li>{{ note }}</li>{% endfor %}</ul>{% endif %}
        {% endif %}
        {% if safety %}
        <p>Checks: {{ safety.checks_run|join(", ") }}</p>
        {% if safety.violations %}<ul>{% for item in safety.violations %}<li>{{ item.check }} · {{ item.message }}</li>{% endfor %}</ul>{% endif %}
        {% endif %}
    </details>
    {% endif %}
</section>
<footer>CleanIq · Local dataset preparation</footer>
</main>
</body>
</html>
"""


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
        export_files: Optional[Dict[str, Path]] = None,
        review_reasons: Optional[Dict[str, int]] = None,
        excluded_rows: int = 0,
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
        files = dict(export_files or {})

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
                excluded_rows=excluded_rows,
            )
            self.logger.info(f"  TXT report: {txt_path}")
            files["txt_report"] = txt_path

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
                export_files=export_files,
                review_reasons=review_reasons,
                excluded_rows=excluded_rows,
            )
            self.logger.info(f"  JSON report: {json_path}")
            files["json_report"] = json_path

        if "html" in selected_formats:
            html_path = self.output_dir / f"{output_name}_report.html"
            self._generate_html_report(
                original_profile,
                cleaned_profile,
                actions,
                html_path,
                processing_time,
                imputed_columns,
                strict_rows,
                review_rows,
                load_diagnostics,
                pipeline_safety,
                files,
                review_reasons,
                excluded_rows,
            )
            self.logger.info(f"  HTML report: {html_path}")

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
        excluded_rows: int = 0,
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
        if excluded_rows:
            lines.append(f"  Excluded From Cleaned Export: {excluded_rows:,}")
            lines.append(
                f"  Cleaned Export Rows: {cleaned_profile.rows - excluded_rows:,}"
            )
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
        original_profile,
        cleaned_profile,
        actions,
        output_path,
        processing_time,
        imputed_columns,
        strict_rows,
        review_rows,
        load_diagnostics,
        pipeline_safety,
        files,
        review_reasons,
        excluded_rows,
    ):
        environment = Environment(autoescape=True)
        environment.filters["countfmt"] = lambda value: (
            f"{value:,}" if value is not None else "—"
        )
        template = environment.from_string(HTML_TEMPLATE)
        summary = self._build_audit_summary(actions)
        groups = Counter(
            (action.operation_name, action.column, action.was_applied, action.reason)
            for action in actions
        )
        labels = {
            "csv": "Complete CSV",
            "excel": "Complete workbook",
            "strict_csv": "Accepted CSV",
            "strict_excel": "Accepted workbook",
            "review_csv": "Review CSV",
            "review_excel": "Review workbook",
            "manifest": "Power BI manifest",
            "json_report": "JSON audit",
            "txt_report": "Text audit",
        }
        reason_labels = {
            "unresolved_null": "Missing value",
            "invalid_numeric": "Invalid number",
            "ambiguous_or_invalid_date": "Invalid or ambiguous date",
            "invalid_email": "Invalid email",
            "invalid_phone": "Invalid phone",
            "invalid_boolean": "Invalid true/false value",
            "estimated_value": "Estimated value",
            "missing_or_error_marker": "Missing or error marker",
        }
        reasons = []
        for key, count in list((review_reasons or {}).items())[:8]:
            column, separator, reason = key.partition(": ")
            if separator:
                label = reason_labels.get(reason, reason.replace("_", " ").capitalize())
                column = f"{column.replace('_', ' ').capitalize()} · {label}"
            else:
                column = column.replace("_", " ").capitalize()
            reasons.append((column, count))
        html = template.render(
            filename=original_profile.filename,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            before=original_profile,
            after=cleaned_profile,
            processing_time=processing_time,
            strict_rows=strict_rows,
            review_rows=review_rows,
            excluded_rows=excluded_rows,
            review_reasons=reasons,
            files=files,
            file_links=[
                (labels[key], path.name, quote(path.name))
                for key, path in files.items()
            ],
            applied_actions=summary["applied_actions"],
            skipped_actions=summary["not_applied_actions"],
            derived_totals=sum(
                a.rows_affected
                for a in actions
                if a.operation_id == "derive_sales_total"
            ),
            action_groups=[(*group, records) for group, records in groups.items()],
            imputed_columns=imputed_columns or {},
            self_check=self._build_report_self_check(
                cleaned_profile, actions, summary, strict_rows, review_rows
            ),
            ingestion=self._build_ingestion_summary(load_diagnostics),
            safety=self._build_safety_summary(pipeline_safety),
        )
        output_path.write_text(html, encoding="utf-8")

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
        export_files: Optional[Dict[str, Path]] = None,
        review_reasons: Optional[Dict[str, int]] = None,
        excluded_rows: int = 0,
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
                "sales_totals_calculated": sum(
                    a.rows_affected
                    for a in actions
                    if a.operation_id == "derive_sales_total"
                ),
                "estimated_values": sum((imputed_columns or {}).values()),
                "strict_rows": strict_rows,
                "review_rows": review_rows,
                "excluded_rows": excluded_rows,
                "cleaned_export_rows": cleaned_profile.rows - excluded_rows,
            },
            "metric_definitions": {
                "rows_cleaned": "Legacy name for the count of rows removed.",
                "values_fixed": "Legacy sum of affected rows across applied operations, including formatting. Rows may repeat.",
                "review_rows": "Includes rows excluded from the cleaned export by the row exclusion rule.",
            },
            "exported_files": {
                key: path.name for key, path in (export_files or {}).items()
            },
            "review_reasons": review_reasons or {},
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
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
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
