"""Fail early on malformed schema and locale configuration."""


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("Configuration must be an object")
    allowed = {
        "rules",
        "load",
        "export",
        "validation",
        "safety",
        "apply_rules",
        "apply_ml",
        "apply_dl",
        "apply_validation",
        "generate_report",
        "generate_markdown_report",
        "report_formats",
        "remove_outlier_flag",
        "anomaly_contamination",
        "impute_missing",
        "fit_dl_on_input",
        "sort_by",
        "derive_date_parts",
        "stats_only",
    }
    if unknown := set(config) - allowed:
        raise ValueError(f"Unknown configuration settings: {sorted(unknown)}")
    for section in ("rules", "load", "export", "validation", "safety"):
        if not isinstance(config.get(section, {}), dict):
            raise ValueError(f"{section} configuration must be an object")
    rules = config.get("rules", {})
    specs = rules.get("column_types", {})
    if not isinstance(specs, dict):
        raise ValueError("column_types must map column names to types")
    valid_types = {"text", "id", "numeric", "integer", "boolean", "date", "datetime"}
    for name, raw in specs.items():
        spec = {"type": raw} if isinstance(raw, str) else raw
        if not isinstance(spec, dict) or spec.get("type") not in valid_types:
            raise ValueError(f"Unsupported type configuration for {name}")
        if spec.get("dayfirst") not in {None, True, False}:
            raise ValueError("dayfirst must be true or false")
        decimal = spec.get("decimal_separator", rules.get("decimal_separator", "."))
        thousands = spec.get(
            "thousands_separator", rules.get("thousands_separator", ",")
        )
        if (
            not isinstance(decimal, str)
            or len(decimal) != 1
            or not isinstance(thousands, str)
            or len(thousands) > 1
            or decimal == thousands
        ):
            raise ValueError(
                "Decimal and thousands separators must be distinct single characters (thousands can be empty)"
            )
    for section, fields in (
        (config, ("sort_by", "derive_date_parts")),
        (
            config.get("export", {}),
            ("required_columns", "key_columns", "exclude_rows_columns"),
        ),
    ):
        for field in fields:
            if not isinstance(section.get(field, []), list):
                raise ValueError(f"{field} must be a list of columns")
    export = config.get("export", {})
    threshold = export.get("exclude_rows_min_issues")
    if threshold is not None and (type(threshold) is not int or threshold < 1):
        raise ValueError(
            "Row exclusion requires a positive whole number of problem fields"
        )
