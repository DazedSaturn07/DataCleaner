#!/usr/bin/env python3
"""Prepare one dataset locally. Model processing is explicitly opt-in."""

import argparse
import logging
from pathlib import Path
from src.cleaner import HybridCleaner
from src.cli import add_cleaning_options, build_config
from src.utils import SUPPORTED_EXTENSIONS, console, setup_logging


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="CleanIq: local dataset preparation for Power BI"
    )
    parser.add_argument("input_file", type=Path)
    parser.add_argument("-o", "--output-name")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    add_cleaning_options(parser)
    return parser.parse_args()


def main():
    args = parse_arguments()
    setup_logging(log_level=logging.DEBUG if args.verbose else logging.INFO)
    extension = (
        ".xes.gz"
        if args.input_file.name.lower().endswith(".xes.gz")
        else args.input_file.suffix.lower()
    )
    if not args.input_file.is_file() or extension not in SUPPORTED_EXTENSIONS:
        console.print("Input must be an existing supported dataset file", style="red")
        return 1
    try:
        cleaner = HybridCleaner(
            build_config(args, reports=not args.no_report), args.output_dir
        )
        result = cleaner.clean_file(str(args.input_file), args.output_name)
        if not result.success:
            console.print(
                f"Failed [{result.failure_class}]: {result.error_message}",
                style="red",
                markup=False,
            )
            return 1
        console.print(
            f"Prepared: {result.accepted_rows:,} accepted, {result.review_rows:,} need review",
            style="green",
        )
        for name in (
            "cleaned_csv_path",
            "cleaned_excel_path",
            "strict_csv_path",
            "strict_excel_path",
            "review_csv_path",
            "review_excel_path",
            "report_path",
            "powerbi_manifest_path",
        ):
            if path := getattr(result, name):
                console.print(str(path), markup=False)
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, TypeError) as exc:
        console.print(str(exc), style="red", markup=False)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
