#!/usr/bin/env python3
"""
Explicit, optional model training for CleanIq.

Scans the training folder (recursively) for clean reference tables, applies the
same deterministic rules as the cleaner, groups tables by schema and trains per
schema:
  - classical imputation strategies and reference fill values (models/classical)
  - an autoencoder anomaly model (models/deep_learning)

A summary of trained schemas is written to models/training_manifest.json.
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.trainer import DEFAULT_MAX_ROWS_PER_SCHEMA, ModelTrainer  # noqa: E402
from src.utils import console, setup_logging  # noqa: E402


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be zero or a positive integer")
    return value


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Train optional CleanIq models from clean reference data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_models.py --max-files 5 --max-rows 10000 --max-rows-per-schema 20000
  python train_models.py --training-dir D:\\clean_tables --epochs 50
  python train_models.py --max-rows-per-schema 0      (no cap; needs enough RAM)
  python train_models.py --synthetic                  (also write dirty test samples)

Put only clean, representative tables in the training folder.
        """,
    )
    parser.add_argument(
        "--training-dir",
        type=Path,
        default=None,
        help="Folder with clean reference tables (default: data/training/)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Where trained models are written (default: models/)",
    )
    parser.add_argument(
        "--max-rows",
        type=_non_negative_int,
        default=0,
        help="Max rows loaded per file (default: 0 = all rows)",
    )
    parser.add_argument(
        "--max-rows-per-schema",
        type=_non_negative_int,
        default=DEFAULT_MAX_ROWS_PER_SCHEMA,
        help=f"Max rows kept per schema (default: {DEFAULT_MAX_ROWS_PER_SCHEMA:,}; 0 = no cap)",
    )
    parser.add_argument(
        "--max-files",
        type=_non_negative_int,
        default=0,
        help="Process only the first N files (default: 0 = all)",
    )
    parser.add_argument(
        "--epochs",
        type=_non_negative_int,
        default=100,
        help="Autoencoder training epochs (default: 100)",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Write a synthetic dirty sample per schema to data/synthetic_dirty/",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    setup_logging(
        log_level=logging.DEBUG if args.verbose else logging.INFO, log_name="trainer"
    )
    max_rows = args.max_rows or None
    max_rows_per_schema = args.max_rows_per_schema or None
    max_files = args.max_files or None

    console.print("[bold magenta]CleanIq · optional model training[/]")
    console.print(f"[dim]  Rows per file: {max_rows or 'all'}[/]")
    console.print(f"[dim]  Rows per schema: {max_rows_per_schema or 'all'}[/]")
    console.print(f"[dim]  Files: {max_files or 'all'} · epochs: {args.epochs}[/]")

    try:
        trainer = ModelTrainer(
            training_data_dir=args.training_dir, models_dir=args.models_dir
        )
        results = trainer.train_all(
            generate_synthetic=args.synthetic,
            max_rows_per_file=max_rows,
            max_rows_per_schema=max_rows_per_schema,
            max_files=max_files,
            epochs=max(1, args.epochs),
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Training interrupted by user[/]")
        return 130
    except Exception as e:
        console.print(f"[red]Error during training:[/] {e}", markup=True)
        return 1

    console.print("")
    trained_both = results["classical_ml_trained"] and results["deep_learning_trained"]
    style = "green" if trained_both and not results["errors"] else "yellow"
    console.print(
        f"[bold {style}]Trained {len(results['schemas'])} schema(s) from "
        f"{results['datasets_processed']} file(s), {results['total_rows_trained']:,} rows[/]"
    )
    if results.get("manifest_path"):
        console.print(f"  Manifest: {results['manifest_path']}", markup=False)
    for error in results["errors"][:20]:
        console.print(f"  • {error}", markup=False)
    if trained_both:
        console.print(
            "[dim]Use the models with: python run_cleaner.py <file> --dl (and --ml/--impute)[/]"
        )
    return 0 if trained_both else 1


if __name__ == "__main__":
    raise SystemExit(main())
