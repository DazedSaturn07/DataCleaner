"""Shared command-line settings for single-file and batch preparation."""

import json
from pathlib import Path


def add_cleaning_options(parser):
    parser.add_argument(
        "--config",
        type=Path,
        help="JSON configuration (schema, locale, required columns)",
    )
    parser.add_argument("--format", choices=["csv", "excel", "both"], default="csv")
    parser.add_argument("--single-output", action="store_true")
    parser.add_argument(
        "--ml", action="store_true", help="Enable statistical outlier detection"
    )
    parser.add_argument(
        "--dl", action="store_true", help="Use a matching trained anomaly model"
    )
    parser.add_argument(
        "--impute",
        action="store_true",
        help="Explicitly fill missing values using estimates",
    )
    parser.add_argument("--no-ml", action="store_true")
    parser.add_argument("--no-dl", action="store_true")
    parser.add_argument("--no-rules", action="store_true")
    parser.add_argument(
        "--deduplicate",
        action="store_true",
        help="Remove exact duplicate rows after formatting",
    )
    parser.add_argument(
        "--sheet", default="0", help="Excel worksheet name or zero-based index"
    )


def build_config(args, reports=True):
    if (getattr(args, "ml", False) or getattr(args, "impute", False)) and args.no_ml:
        raise ValueError("--ml/--impute cannot be combined with --no-ml")
    if getattr(args, "dl", False) and args.no_dl:
        raise ValueError("--dl cannot be combined with --no-dl")
    config = {}
    if getattr(args, "config", None):
        config = json.loads(args.config.read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict):
            raise ValueError("Configuration must be a JSON object")
    config.update(
        apply_rules=not args.no_rules,
        apply_ml=bool(getattr(args, "ml", False) or getattr(args, "impute", False))
        and not args.no_ml,
        apply_dl=bool(getattr(args, "dl", False)) and not args.no_dl,
        impute_missing=bool(getattr(args, "impute", False)),
        generate_report=reports,
    )
    config.setdefault("rules", {})
    if getattr(args, "deduplicate", False):
        config["rules"]["remove_duplicates"] = True
    config.setdefault("load", {})
    sheet = getattr(args, "sheet", "0")
    config["load"].setdefault("sheet_name", int(sheet) if sheet.isdigit() else sheet)
    config.setdefault("export", {})
    config["export"].update(
        export_mode="single" if getattr(args, "single_output", False) else "both",
        include_csv=getattr(args, "format", "csv") != "excel",
        include_excel=getattr(args, "format", "csv") != "csv",
    )
    return config
