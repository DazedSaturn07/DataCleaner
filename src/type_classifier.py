"""Bounded semantic profiling; classification is advice, not permission to overwrite."""

import re

import pandas as pd

from .parsing import (
    CONTACT_NAME_HINTS,
    DATE_NAME_HINTS,
    is_identifier,
    looks_like_date,
    name_has_hint,
    parse_date,
    parse_number,
)

BOOLEAN_TOKENS = {
    "true",
    "false",
    "yes",
    "no",
    "y",
    "n",
    "on",
    "off",
    "enabled",
    "disabled",
}
EMAIL_PATTERN = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
PHONE_PATTERN = re.compile(r"\+?[\d\s().-]{7,25}")
TIME_PATTERN = re.compile(r"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d+)?")
FREE_TEXT_HINTS = ("note", "comment", "description", "address")
# A column name only declares a type when this share of values supports it.
NAME_HINT_EVIDENCE = 0.3


def _classify_value(value, contact_column):
    text = str(value).strip()
    if pd.api.types.is_bool(value) or text.lower() in BOOLEAN_TOKENS:
        return "boolean"
    if "@" in text and EMAIL_PATTERN.fullmatch(text):
        return "email"
    if contact_column:
        return "phone" if PHONE_PATTERN.fullmatch(text) else "text"
    if TIME_PATTERN.fullmatch(text):
        return "time"
    if looks_like_date(text):
        return "date" if parse_date(value) is not None else "text"
    if parse_number(value) is not None:
        return "numeric"
    return "text"


def classify_majority_type(series, threshold=0.7):
    sample = series.dropna().head(1000)
    name = str(series.name or "").lower()
    total = len(sample)
    contact_column = name_has_hint(name, CONTACT_NAME_HINTS)
    counts = dict.fromkeys(
        ("numeric", "date", "time", "email", "phone", "boolean", "id", "text"), 0
    )
    if is_identifier(name, series) and not contact_column:
        counts["id"] = total
    else:
        for value in sample:
            counts[_classify_value(value, contact_column)] += 1

    target = max(counts, key=counts.get) if total else "unknown"
    confidence = counts.get(target, 0) / total if total else 0.0

    def supported(kind):
        return total and counts[kind] / total >= NAME_HINT_EVIDENCE

    # A date/contact name declares review intent when enough values support it,
    # so the remaining invalid tokens are routed to review.
    if (
        name_has_hint(name, DATE_NAME_HINTS)
        and not name.endswith("_time")
        and not pd.api.types.is_numeric_dtype(series)
        and (pd.api.types.is_datetime64_any_dtype(series) or supported("date"))
    ):
        target = "date"
    elif "email" in name and supported("email"):
        target = "email"
    elif contact_column and supported("phone"):
        target = "phone"
    elif target != "unknown" and confidence < threshold:
        target = "text"

    if target == "text":
        unique_ratio = sample.astype(str).nunique() / total if total else 0
        target = (
            "free_text"
            if unique_ratio >= 0.8 or name_has_hint(name, FREE_TEXT_HINTS)
            else "category"
        )
    valid = counts.get(target, counts["text"])
    return {
        "target_type": target,
        "confidence": confidence,
        "valid_count": valid,
        "invalid_count": total - valid,
        "null_count": int(series.isna().sum()),
        "convertible_count": 0,
        "unconvertible_count": total - valid,
    }
