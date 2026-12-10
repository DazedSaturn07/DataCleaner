"""Audit metadata (name, category, risk) for the rule engine's operations."""

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class PreprocessingOperation:
    id: str
    name: str
    category: str
    risk_level: str  # low | medium | high | critical
    reversible: bool


_OPERATIONS = [
    PreprocessingOperation(
        "normalize_headers", "Normalize Headers", "schema", "low", True
    ),
    PreprocessingOperation(
        "remove_blank_rows", "Remove Blank Rows", "row_cleaning", "low", False
    ),
    PreprocessingOperation(
        "remove_blank_columns", "Remove Blank Columns", "column_cleaning", "low", False
    ),
    PreprocessingOperation(
        "standardize_null_markers",
        "Standardize Null Markers",
        "missing_values",
        "low",
        True,
    ),
    PreprocessingOperation(
        "trim_whitespace", "Trim Whitespace", "text_cleaning", "low", False
    ),
    PreprocessingOperation(
        "collapse_multiple_spaces",
        "Collapse Multiple Spaces",
        "text_cleaning",
        "low",
        False,
    ),
    PreprocessingOperation(
        "remove_hidden_characters",
        "Remove Hidden Characters",
        "text_cleaning",
        "low",
        False,
    ),
    PreprocessingOperation(
        "standardize_text_case", "Standardize Text Case", "text_cleaning", "low", True
    ),
    PreprocessingOperation(
        "standardize_date_format",
        "Standardize Date Format",
        "date_cleaning",
        "low",
        True,
    ),
    PreprocessingOperation(
        "normalize_currency", "Normalize Currency", "numeric_cleaning", "medium", True
    ),
    PreprocessingOperation(
        "derive_sales_total",
        "Calculate Sales Total",
        "numeric_cleaning",
        "medium",
        True,
    ),
    PreprocessingOperation(
        "normalize_percentages",
        "Normalize Percentages",
        "numeric_cleaning",
        "medium",
        True,
    ),
    PreprocessingOperation(
        "exact_duplicate_rows",
        "Remove Exact Duplicate Rows",
        "deduplication",
        "low",
        False,
    ),
    PreprocessingOperation(
        "validate_email", "Validate Email", "validation", "low", True
    ),
    PreprocessingOperation(
        "validate_phone", "Validate Phone", "validation", "medium", True
    ),
]

REGISTRY: Dict[str, PreprocessingOperation] = {op.id: op for op in _OPERATIONS}


def get_operation_by_id(op_id: str) -> Optional[PreprocessingOperation]:
    return REGISTRY.get(op_id)
