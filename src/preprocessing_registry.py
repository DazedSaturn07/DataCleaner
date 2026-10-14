from dataclasses import dataclass
from typing import List, Optional
from enum import Enum


class OperationCategory(str, Enum):
    """Canonical category labels for all preprocessing operations."""

    SCHEMA = "schema"
    ROW_CLEANING = "row_cleaning"
    COLUMN_CLEANING = "column_cleaning"
    MISSING_VALUES = "missing_values"
    TEXT_NORMALIZATION = "text_cleaning"
    VALUE_STANDARDIZATION = "value_standardization"
    CATEGORICAL_CLEANING = "categorical_cleaning"
    TYPE_VALIDATION = "type_validation"
    TYPE_CONVERSION = "type_conversion"
    DATE_CLEANING = "date_cleaning"
    DATE_TRANSFORMATION = "date_transformation"
    NUMERIC_CLEANING = "numeric_cleaning"
    NUMERIC_OR_ID = "numeric_or_id_cleaning"
    SCHEMA_SAFETY = "schema_safety"
    DEDUPLICATION = "deduplication"
    TRANSFORMATION = "transformation"
    TEXT_EXTRACTION = "text_extraction"
    VALIDATION = "validation"
    OUTLIER_DETECTION = "outlier_detection"
    DEEP_ANOMALY = "deep_anomaly_detection"
    UNIT_CLEANING = "unit_cleaning"
    FEATURE_QUALITY = "feature_quality"
    LOCATION_CLEANING = "location_cleaning"
    PRIVACY = "privacy"
    RESHAPING = "reshaping"
    AGGREGATION = "aggregation"
    OTHER = "other"


class OperationRiskLevel(str, Enum):
    """Risk levels for preprocessing operations."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class PreprocessingOperation:
    """Definition of a preprocessing operation."""

    id: str
    name: str
    category: str
    target_data_types: List[str]
    detection_logic: str
    fix_logic: str
    risk_level: str  # low, medium, high, critical
    reversible: bool
    explanation_template: str


# Define the central registry
REGISTRY = [
    PreprocessingOperation(
        id="normalize_headers",
        name="Normalize Headers",
        category="schema",
        target_data_types=["all"],
        detection_logic="Check for spaces, special characters, casing differences, or duplicates in column names.",
        fix_logic="Trim, lowercase/title-case, replace spaces with underscores, and deduplicate.",
        risk_level="low",
        reversible=True,
        explanation_template="Normalized header '{old_val}' to '{new_val}'.",
    ),
    PreprocessingOperation(
        id="remove_blank_rows",
        name="Remove Blank Rows",
        category="row_cleaning",
        target_data_types=["all"],
        detection_logic="Check if all elements in a row are missing/null.",
        fix_logic="Remove the row.",
        risk_level="low",
        reversible=False,
        explanation_template="Removed completely empty row.",
    ),
    PreprocessingOperation(
        id="remove_blank_columns",
        name="Remove Blank Columns",
        category="column_cleaning",
        target_data_types=["all"],
        detection_logic="Check if all elements in a column are missing/null or above threshold.",
        fix_logic="Remove the column.",
        risk_level="low",
        reversible=False,
        explanation_template="Removed empty column '{column}'.",
    ),
    PreprocessingOperation(
        id="standardize_null_markers",
        name="Standardize Null Markers",
        category="missing_values",
        target_data_types=["string", "categorical"],
        detection_logic="Check for known text representations of nulls like 'NA', 'N/A', '-', '?', 'null'.",
        fix_logic="Convert to proper np.nan.",
        risk_level="low",
        reversible=True,
        explanation_template="Converted text null marker '{old_val}' to standard missing value.",
    ),
    PreprocessingOperation(
        id="trim_whitespace",
        name="Trim Whitespace",
        category="text_cleaning",
        target_data_types=["string"],
        detection_logic="Check for leading or trailing spaces.",
        fix_logic="Strip leading and trailing spaces.",
        risk_level="low",
        reversible=False,
        explanation_template="Trimmed whitespace from '{old_val}'.",
    ),
    PreprocessingOperation(
        id="collapse_multiple_spaces",
        name="Collapse Multiple Spaces",
        category="text_cleaning",
        target_data_types=["string"],
        detection_logic="Check for multiple consecutive spaces inside text.",
        fix_logic="Replace multiple spaces with a single space.",
        risk_level="low",
        reversible=False,
        explanation_template="Collapsed multiple spaces in '{old_val}'.",
    ),
    PreprocessingOperation(
        id="remove_hidden_characters",
        name="Remove Hidden Characters",
        category="text_cleaning",
        target_data_types=["string"],
        detection_logic="Check for non-printable characters, tabs, zero-width spaces, etc.",
        fix_logic="Remove non-printable characters using regex.",
        risk_level="low",
        reversible=False,
        explanation_template="Removed hidden/non-printable characters from '{old_val}'.",
    ),
    PreprocessingOperation(
        id="standardize_text_case",
        name="Standardize Text Case",
        category="text_cleaning",
        target_data_types=["string", "categorical"],
        detection_logic="Check for inconsistent casing within a column.",
        fix_logic="Convert to lowercase, uppercase, or title case based on majority or configuration.",
        risk_level="low",
        reversible=True,
        explanation_template="Standardized case from '{old_val}' to '{new_val}'.",
    ),
    PreprocessingOperation(
        id="convert_data_types",
        name="Convert Data Types",
        category="type_conversion",
        target_data_types=["all"],
        detection_logic="Check inferred type against current dtype.",
        fix_logic="Convert string to numeric/date/boolean/category where safe.",
        risk_level="medium",
        reversible=True,
        explanation_template="Converted '{old_val}' to type {new_type}.",
    ),
    PreprocessingOperation(
        id="parse_dates",
        name="Parse Dates",
        category="date_cleaning",
        target_data_types=["string", "datetime"],
        detection_logic="Check for various date string formats and Excel serials.",
        fix_logic="Parse to standard datetime using dateutil or pandas to_datetime.",
        risk_level="medium",
        reversible=True,
        explanation_template="Parsed date string '{old_val}' into datetime '{new_val}'.",
    ),
    PreprocessingOperation(
        id="standardize_date_format",
        name="Standardize Date Format",
        category="date_cleaning",
        target_data_types=["datetime"],
        detection_logic="Format dates inconsistently stored.",
        fix_logic="Convert to ISO-8601 or configured format.",
        risk_level="low",
        reversible=True,
        explanation_template="Reformatted date '{old_val}' to '{new_val}'.",
    ),
    PreprocessingOperation(
        id="normalize_currency",
        name="Normalize Currency",
        category="numeric_cleaning",
        target_data_types=["string"],
        detection_logic="Check for currency symbols ($ € £ etc) and commas.",
        fix_logic="Strip symbols/commas and convert to float.",
        risk_level="medium",
        reversible=True,
        explanation_template="Converted currency string '{old_val}' to numeric '{new_val}'.",
    ),
    PreprocessingOperation(
        id="normalize_percentages",
        name="Normalize Percentages",
        category="numeric_cleaning",
        target_data_types=["string"],
        detection_logic="Check for % symbol.",
        fix_logic="Strip % and convert to decimal (e.g. 45% -> 0.45).",
        risk_level="medium",
        reversible=True,
        explanation_template="Converted percentage '{old_val}' to decimal '{new_val}'.",
    ),
    PreprocessingOperation(
        id="exact_duplicate_rows",
        name="Remove Exact Duplicate Rows",
        category="deduplication",
        target_data_types=["all"],
        detection_logic="Check for rows where all values match.",
        fix_logic="Drop duplicates keeping first/last/none.",
        risk_level="low",
        reversible=False,
        explanation_template="Removed exact duplicate row.",
    ),
    PreprocessingOperation(
        id="validate_email",
        name="Validate Email",
        category="validation",
        target_data_types=["string"],
        detection_logic="Check email pattern regex.",
        fix_logic="Flag invalid emails, lowercase valid ones.",
        risk_level="low",
        reversible=True,
        explanation_template="Validated and formatted email '{old_val}' to '{new_val}'.",
    ),
    PreprocessingOperation(
        id="validate_phone",
        name="Validate Phone",
        category="validation",
        target_data_types=["string"],
        detection_logic="Check phone number pattern.",
        fix_logic="Strip formatting and validate length/country code.",
        risk_level="medium",
        reversible=True,
        explanation_template="Standardized phone '{old_val}' to '{new_val}'.",
    ),
    PreprocessingOperation(
        id="standardize_boolean_values",
        name="Standardize Boolean Values",
        category="type_conversion",
        target_data_types=["string", "boolean"],
        detection_logic="Identify yes/no, y/n, t/f, 1/0, active/inactive.",
        fix_logic="Convert to True/False.",
        risk_level="low",
        reversible=True,
        explanation_template="Converted boolean string '{old_val}' to {new_val}.",
    ),
]


def get_operation_by_id(op_id: str) -> Optional[PreprocessingOperation]:
    for op in REGISTRY:
        if op.id == op_id:
            return op
    return None


def get_operations_by_category(category: str) -> List[PreprocessingOperation]:
    return [op for op in REGISTRY if op.category == category]


def get_operations_by_risk(risk_level) -> List[PreprocessingOperation]:
    """Filter operations by risk level (accepts OperationRiskLevel or str)."""
    level_str = (
        risk_level.value
        if isinstance(risk_level, OperationRiskLevel)
        else str(risk_level)
    )
    return [op for op in REGISTRY if op.risk_level == level_str]


# ---------------------------------------------------------------------------
# Singleton registry class (wraps the flat REGISTRY list)
# ---------------------------------------------------------------------------
_registry_instance: Optional["OperationRegistry"] = None


class OperationRegistry:
    """
    Singleton wrapper around the flat REGISTRY list.
    Provides typed lookup methods for use in tests and the rule engine.
    """

    def __new__(cls) -> "OperationRegistry":
        global _registry_instance
        if _registry_instance is None:
            _registry_instance = super().__new__(cls)
            _registry_instance._operations = {op.id: op for op in REGISTRY}
        return _registry_instance

    def get_all_operations(self) -> List[PreprocessingOperation]:
        return list(self._operations.values())

    def get_operation(self, op_id: str) -> Optional[PreprocessingOperation]:
        return self._operations.get(op_id)

    def get_operations_by_category(self, category) -> List[PreprocessingOperation]:
        cat_str = (
            category.value if isinstance(category, OperationCategory) else str(category)
        )
        return [op for op in self._operations.values() if op.category == cat_str]

    def get_operations_by_risk(self, risk_level) -> List[PreprocessingOperation]:
        level_str = (
            risk_level.value
            if isinstance(risk_level, OperationRiskLevel)
            else str(risk_level)
        )
        return [op for op in self._operations.values() if op.risk_level == level_str]
