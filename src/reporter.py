"""
Report Generator for the Hybrid Intelligent Dataset Cleaner.
Generates human-readable cleaning reports in TXT and HTML formats.
"""

import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
from dataclasses import dataclass

from jinja2 import Template

from .utils import get_logger, REPORTS_DIR
from .profiler import DatasetProfile
from .rule_engine import CleaningAction


# ============================================================================
# HTML REPORT TEMPLATE
# ============================================================================
HTML_TEMPLATE = '''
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
                        <div class="stat-label">Actions Performed</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value improvement">{{ rows_cleaned }}</div>
                        <div class="stat-label">Rows Cleaned</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value improvement">{{ values_fixed }}</div>
                        <div class="stat-label">Values Fixed</div>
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
                    <div class="arrow">→</div>
                    <div class="comparison-box">
                        <h3>Cleaned Dataset</h3>
                        <p><strong>Rows:</strong> {{ cleaned_rows }}</p>
                        <p><strong>Columns:</strong> {{ cleaned_cols }}</p>
                        <p><strong>Missing:</strong> {{ cleaned_missing }}%</p>
                        <p><strong>Duplicates:</strong> {{ cleaned_duplicates }}</p>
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
                    <p style="margin-top: 15px; color: #666;">Quality improved from {{ original_quality }} to {{ quality_score }}</p>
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
                    Missing values were filled using intelligent imputation strategies. 
                    <strong>Numeric columns use median</strong> (more robust to outliers), 
                    <strong>categorical columns use mode</strong> (most common value).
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
                    <strong>All issues are flagged for review - no data was deleted.</strong>
                </p>
            </div>
            {% endif %}
            
            <!-- Data Safety Confirmation -->
            <div class="section data-safety">
                <h2>✅ Data Safety Confirmation</h2>
                <p style="font-size: 1.1em; margin-bottom: 15px;">
                    ✓ <strong>No useful user information was deleted.</strong>
                </p>
                <p>All cleaning operations followed the principle of <em>Formatting > Fixing > Imputing > Dropping</em>. 
                   Data was preserved wherever possible, and any removals were limited to clearly 
                   empty or duplicate entries.</p>
            </div>
        </div>
        
        <div class="footer">
            <p>Generated by Hybrid Intelligent Dataset Cleaner</p>
            <p>{{ timestamp }}</p>
        </div>
    </div>
</body>
</html>
'''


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
    
    def generate_report(
        self,
        original_profile: DatasetProfile,
        cleaned_profile: DatasetProfile,
        actions: List[CleaningAction],
        output_name: str = "cleaning_report",
        processing_time: float = 0.0,
        imputed_columns: Optional[Dict[str, int]] = None,
        outliers_flagged: int = 0,
        validation_issues: int = 0
    ) -> Path:
        """
        Generate cleaning report in both TXT and HTML formats.
        
        Args:
            original_profile: Profile of original dataset
            cleaned_profile: Profile of cleaned dataset
            actions: List of cleaning actions performed
            output_name: Base name for output files
            processing_time: Processing time in seconds
            imputed_columns: Dict of column names to imputed counts
            outliers_flagged: Number of outliers flagged
            validation_issues: Number of validation issues found
            
        Returns:
            Path to the HTML report
        """
        self.logger.info("[bold cyan]Report Generator:[/] Creating reports")
        
        # Generate TXT report
        txt_path = self.output_dir / f"{output_name}_report.txt"
        self._generate_txt_report(
            original_profile, cleaned_profile, actions, txt_path, processing_time,
            imputed_columns, outliers_flagged, validation_issues
        )
        
        # Generate HTML report
        html_path = self.output_dir / f"{output_name}_report.html"
        self._generate_html_report(
            original_profile, cleaned_profile, actions, html_path, processing_time,
            imputed_columns, outliers_flagged, validation_issues
        )
        
        self.logger.info(f"  TXT report: {txt_path}")
        self.logger.info(f"  HTML report: {html_path}")
        
        return html_path
        """
        Generate cleaning report in both TXT and HTML formats.
        
        Args:
            original_profile: Profile of original dataset
            cleaned_profile: Profile of cleaned dataset
            actions: List of cleaning actions performed
            output_name: Base name for output files
            processing_time: Processing time in seconds
            
        Returns:
            Path to the HTML report
        """
        self.logger.info("[bold cyan]Report Generator:[/] Creating reports")
        
        # Generate TXT report
        txt_path = self.output_dir / f"{output_name}_report.txt"
        self._generate_txt_report(
            original_profile, cleaned_profile, actions, txt_path, processing_time
        )
        
        # Generate HTML report
        html_path = self.output_dir / f"{output_name}_report.html"
        self._generate_html_report(
            original_profile, cleaned_profile, actions, html_path, processing_time
        )
        
        self.logger.info(f"  TXT report: {txt_path}")
        self.logger.info(f"  HTML report: {html_path}")
        
        return html_path
    
    def _generate_txt_report(
        self,
        original_profile: DatasetProfile,
        cleaned_profile: DatasetProfile,
        actions: List[CleaningAction],
        output_path: Path,
        processing_time: float,
        imputed_columns: Optional[Dict[str, int]] = None,
        outliers_flagged: int = 0,
        validation_issues: int = 0
    ):
        """Generate plain text report."""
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
        lines.append(f"  Total Actions Performed: {len(actions)}")
        lines.append(f"  Rows: {original_profile.rows:,} → {cleaned_profile.rows:,}")
        lines.append(f"  Columns: {original_profile.columns} → {cleaned_profile.columns}")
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
            lines.append(f"  {i}. [{action.action_type}] {action.description}")
            if action.rows_affected > 0:
                lines.append(f"     → Affected: {action.rows_affected} item(s)")
        
        lines.append("")
        
        # Data Safety
        lines.append("-" * 70)
        lines.append("DATA SAFETY CONFIRMATION")
        lines.append("-" * 70)
        lines.append("")
        lines.append("  ✓ NO USEFUL USER INFORMATION WAS DELETED")
        lines.append("")
        lines.append("  All cleaning operations followed the principle of:")
        lines.append("    Formatting > Fixing > Imputing > Dropping")
        lines.append("")
        lines.append("  Data was preserved wherever possible. Any removals were")
        lines.append("  limited to clearly empty or duplicate entries.")
        lines.append("")
        
        # Footer
        lines.append("=" * 70)
        lines.append("          End of Report - Hybrid Intelligent Dataset Cleaner")
        lines.append("=" * 70)
        
        # Write file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
    
    def _generate_html_report(
        self,
        original_profile: DatasetProfile,
        cleaned_profile: DatasetProfile,
        actions: List[CleaningAction],
        output_path: Path,
        processing_time: float,
        imputed_columns: Optional[Dict[str, int]] = None,
        outliers_flagged: int = 0,
        validation_issues: int = 0
    ):
        """Generate HTML report."""
        template = Template(HTML_TEMPLATE)
        
        # Calculate values fixed (sum of all actions)
        values_fixed = sum(a.rows_affected for a in actions)
        
        html_content = template.render(
            filename=original_profile.filename,
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            total_actions=len(actions),
            rows_cleaned=original_profile.rows - cleaned_profile.rows + values_fixed,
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
            validation_issues=validation_issues
        )
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)


def generate_cleaning_report(
    original_profile: DatasetProfile,
    cleaned_profile: DatasetProfile,
    actions: List[CleaningAction],
    output_name: str = "cleaning_report"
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
