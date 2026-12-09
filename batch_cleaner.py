#!/usr/bin/env python3
"""
Batch Cleaner - Fast Parallel Processing for Large Datasets

Optimized for processing 100s of files efficiently:
- Uses multiprocessing for true parallelism
- Configurable concurrency
- Minimal overhead (skips reports by default)
- Progress tracking

Usage:
    python batch_cleaner.py /path/to/files --workers 4
    python batch_cleaner.py /path/to/files --workers 8 --with-reports
    python batch_cleaner.py /path/to/csv_file --no-ml --no-dl
"""

import sys
import argparse
import multiprocessing
import os
import traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
from typing import List, Dict, Any

sys.path.insert(0, str(Path(__file__).parent))

from src.cleaner import HybridCleaner
from src.utils import (
    setup_logging,
    console,
    load_dataset_with_diagnostics,
    discover_dataset_files,
)
from src.cli import add_cleaning_options, build_config


def resolve_worker_count(workers: str, file_count: int) -> int:
    """Resolve and validate the requested worker count for this batch."""
    if file_count < 1:
        return 1

    if workers.lower() == "auto":
        requested = min(4, multiprocessing.cpu_count())
    else:
        try:
            requested = int(workers)
        except ValueError as exc:
            raise ValueError("--workers must be a positive integer or 'auto'") from exc

    if requested < 1:
        raise ValueError("--workers must be at least 1")

    return min(requested, file_count)


def build_cleaner_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Build the HybridCleaner config from batch CLI flags."""
    if args.stats_only:
        return {
            "stats_only": True,
            "apply_rules": False,
            "apply_ml": False,
            "apply_dl": False,
            "generate_report": False,
            "generate_markdown_report": False,
            "apply_validation": False,
        }
    return build_config(args, reports=args.with_reports)


def _worker_failure_result(
    file_path: Path,
    error: str,
    started_at: datetime,
    failure_class: str = "unknown",
    diagnostics: Dict[str, Any] = None,
) -> Dict[str, Any]:
    finished_at = datetime.now()
    return {
        "file": str(file_path),
        "success": False,
        "error": error,
        "failure_class": failure_class,
        "diagnostics": diagnostics,
        "time": round((finished_at - started_at).total_seconds(), 2),
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "worker_pid": os.getpid(),
        # Full traceback kept under a debug key, not as the primary signal.
        "debug": {"traceback": traceback.format_exc()},
    }


def _diagnostics_to_dict(diag) -> Dict[str, Any]:
    """Serialize LoadDiagnostics (or None) into a compact JSON-safe dict."""
    if diag is None:
        return None
    return {
        "encoding": getattr(diag, "encoding_used", None),
        "delimiter": getattr(diag, "delimiter_used", None),
        "parser_engine": getattr(diag, "parser_engine", None),
        "parser_status": (
            "failed"
            if getattr(diag, "failure_class", None)
            else ("recovered" if getattr(diag, "recovery_used", False) else "clean")
        ),
        "recovered_rows": getattr(diag, "recovered_rows", 0),
        "skipped_rows": getattr(diag, "skipped_rows", 0),
        "had_nul_bytes": getattr(diag, "had_nul_bytes", False),
        "failure_class": getattr(diag, "failure_class", None),
    }


def clean_single_file(
    input_path: str, output_dir: str, config: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Wrapper function to clean a single file (runs in worker process).

    Args:
        input_path: Path to input file
        output_dir: Output directory
        config: Cleaning configuration

    Returns:
        Dictionary with results
    """
    file_path = Path(input_path)
    started_at = datetime.now()

    try:
        if config.get("stats_only"):
            from src.profiler import DataProfiler

            df, diagnostics = load_dataset_with_diagnostics(
                file_path, silent=True, **config.get("load", {})
            )
            profile = DataProfiler().profile(df, file_path.name)
            return {
                "file": str(file_path),
                "success": True,
                "rows": profile.rows,
                "columns": profile.columns,
                "quality_score": profile.overall_quality_score,
                "diagnostics": diagnostics.as_dict(),
                "time": (datetime.now() - started_at).total_seconds(),
                "worker_pid": os.getpid(),
                "started_at": started_at.isoformat(),
                "finished_at": datetime.now().isoformat(),
            }
        cleaner = HybridCleaner(config=config, output_dir=Path(output_dir))
        result = cleaner.clean_file(str(file_path))
        finished_at = datetime.now()

        diag_dict = _diagnostics_to_dict(getattr(result, "load_diagnostics", None))

        return {
            "file": str(file_path),
            "success": result.success,
            "failure_class": getattr(result, "failure_class", None),
            "time": result.processing_time_seconds,
            "started_at": started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "worker_pid": os.getpid(),
            "actions": result.total_actions,
            "rows_removed": result.rows_removed,
            "columns_removed": result.columns_removed,
            "values_imputed": result.values_imputed,
            "anomalies_flagged": result.anomalies_flagged,
            "validation_issues": result.validation_issues,
            "safety_passed": getattr(result, "safety_passed", None),
            "diagnostics": diag_dict,
            "schema_recovery": bool(result.actions_summary.get("text_to_columns", 0))
            if result.actions_summary
            else False,
            "output_csv": str(result.cleaned_csv_path)
            if result.cleaned_csv_path
            else None,
            "output_excel": str(result.cleaned_excel_path)
            if result.cleaned_excel_path
            else None,
            "strict_output_csv": str(result.strict_csv_path)
            if result.strict_csv_path
            else None,
            "review_output_csv": str(result.review_csv_path)
            if result.review_csv_path
            else None,
            "report_html": str(result.report_path) if result.report_path else None,
            "report_markdown": str(result.markdown_report_path)
            if result.markdown_report_path
            else None,
            "powerbi_manifest": str(result.powerbi_manifest_path)
            if result.powerbi_manifest_path
            else None,
            "accepted_rows": result.accepted_rows,
            "review_rows": result.review_rows,
            "error": result.error_message,
        }
    except Exception as e:
        failure_class = e.__class__.__name__
        diag = None
        if hasattr(e, "diagnostics"):
            diag = _diagnostics_to_dict(getattr(e, "diagnostics"))
            fc = getattr(getattr(e, "diagnostics"), "failure_class", None)
            if fc:
                failure_class = fc
        return _worker_failure_result(
            file_path, str(e), started_at, failure_class, diag
        )


def find_data_files(path: Path, extensions=None, excluded_dir=None) -> List[Path]:
    excluded = (excluded_dir,) if excluded_dir else ()
    return discover_dataset_files(path, extensions=extensions, excluded_dirs=excluded)


def main():
    parser = argparse.ArgumentParser(
        description="Batch Cleaner - Fast Parallel Processing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process folder with 4 workers
  python batch_cleaner.py /data/dirty_datasets --workers 4

  # Use all available CPU cores
  python batch_cleaner.py /data/ --workers auto

  # Include reports (slower but detailed)
  python batch_cleaner.py /data/ --workers 4 --with-reports

  # Fast mode: skip ML and DL (fastest)
  python batch_cleaner.py /data/ --workers 8 --no-ml --no-dl

  # Process single file
  python batch_cleaner.py file.csv
        """,
    )

    parser.add_argument(
        "input_path", type=str, help="Path to input file or folder containing datasets"
    )

    parser.add_argument(
        "--workers",
        type=str,
        default="2",
        help='Number of parallel workers. Use "auto" for CPU count (default: 2)',
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: reports/)",
    )

    parser.add_argument(
        "--with-reports",
        action="store_true",
        help="Generate detailed HTML reports (slower)",
    )

    add_cleaning_options(parser)

    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Only generate summary statistics (fastest)",
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(log_level=20)  # INFO level

    # Validate input path
    input_path = Path(args.input_path)
    if not input_path.exists():
        console.print(f"[red]Error:[/] Path not found: {input_path}")
        sys.exit(1)

    # Find files to process
    files = find_data_files(
        input_path, excluded_dir=args.output_dir or Path(__file__).parent / "reports"
    )
    if not files:
        console.print(f"[red]Error:[/] No data files found in {input_path}")
        sys.exit(1)

    console.print("\n[bold cyan]🚀 Batch Cleaner Starting[/]")
    console.print(f"   Files: {len(files)}")
    console.print(
        f"   Total Size: ~{sum(f.stat().st_size for f in files) / (1024**3):.1f} GB"
    )

    # Determine number of workers
    try:
        num_workers = resolve_worker_count(args.workers, len(files))
    except ValueError as exc:
        parser.error(str(exc))

    console.print(f"   Workers: {num_workers}\n")
    if args.dl and num_workers > 1:
        parser.error(
            "Deep learning batches require --workers 1 to avoid GPU memory contention"
        )

    # Build configuration
    try:
        config = build_cleaner_config(args)
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))

    # Set output directory
    output_dir = args.output_dir or str(Path(__file__).parent / "reports")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    results = []
    start_time = datetime.now()

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Submit all jobs
        futures = {
            executor.submit(clean_single_file, str(f), output_dir, config): f
            for f in files
        }

        # Process results as they complete
        completed = 0
        total = len(files)

        for future in as_completed(futures):
            completed += 1
            file_path = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "file": str(file_path),
                    "success": False,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "time": 0,
                    "started_at": None,
                    "finished_at": datetime.now().isoformat(),
                    "worker_pid": None,
                }
            results.append(result)

            status = "[green]✓[/]" if result["success"] else "[red]✗[/]"
            console.print(
                f"[{completed}/{total}] {status} {Path(result['file']).name} "
                f"({result['time']:.1f}s)"
            )

    # Generate summary
    elapsed = (datetime.now() - start_time).total_seconds()
    successful = sum(1 for r in results if r["success"])
    failed = len(results) - successful

    total_rows_removed = sum(r.get("rows_removed", 0) for r in results if r["success"])
    total_values_imputed = sum(
        r.get("values_imputed", 0) for r in results if r["success"]
    )
    total_anomalies = sum(
        r.get("anomalies_flagged", 0) for r in results if r["success"]
    )

    console.print("\n[bold cyan]═══ BATCH COMPLETE ═══[/]")
    console.print(f"[green]✓ Successful:[/] {successful}/{total}")
    console.print(f"[red]✗ Failed:[/] {failed}/{total}")
    console.print(
        f"[yellow]⏱ Total Time:[/] {elapsed:.1f}s ({elapsed / total:.1f}s per file)"
    )
    console.print("[cyan]📊 Stats:[/]")
    console.print(f"   • Rows removed: {total_rows_removed:,}")
    console.print(f"   • Values imputed: {total_values_imputed:,}")
    console.print(f"   • Anomalies flagged: {total_anomalies:,}")
    console.print(f"[cyan]📁 Output:[/] {output_dir}\n")

    # Save summary
    summary = {
        "total_files": total,
        "successful": successful,
        "failed": failed,
        "elapsed_seconds": elapsed,
        "per_file_average": elapsed / total,
        "worker_count": num_workers,
        "output_dir": output_dir,
        "config": config,
        "started_at": start_time.isoformat(),
        "finished_at": datetime.now().isoformat(),
        "statistics": {
            "rows_removed": total_rows_removed,
            "values_imputed": total_values_imputed,
            "anomalies_flagged": total_anomalies,
        },
        "results": results,
    }

    summary_file = (
        Path(output_dir)
        / f"batch_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

    console.print(f"[dim]Summary saved to: {summary_file}[/]")

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
