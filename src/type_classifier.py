"""Bounded semantic profiling; classification is advice, not permission to overwrite."""

import re
import pandas as pd
from .parsing import is_identifier, parse_number, parse_date, looks_like_date


def classify_majority_type(series, threshold=0.7):
    non_null = series.dropna()
    sample = non_null.head(1000)
    name = str(series.name or "").lower()
    counts = {
        key: 0
        for key in (
            "numeric",
            "date",
            "time",
            "email",
            "phone",
            "boolean",
            "id",
            "text",
        )
    }
    if is_identifier(name, series) and not any(
        t in name for t in ("phone", "mobile", "fax")
    ):
        counts["id"] = len(sample)
    else:
        boolean_values = {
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
        for value in sample:
            text = str(value).strip()
            if pd.api.types.is_bool(value) or text.lower() in boolean_values:
                target = "boolean"
            elif "@" in text and re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", text):
                target = "email"
            elif any(t in name for t in ("phone", "mobile", "fax")):
                target = (
                    "phone" if re.fullmatch(r"\+?[\d\s().-]{7,25}", text) else "text"
                )
            elif re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d+)?", text):
                target = "time"
            elif looks_like_date(text):
                target = "date" if parse_date(value) is not None else "text"
            elif parse_number(value) is not None:
                target = "numeric"
            else:
                target = "text"
            counts[target] += 1
    total_sample = len(sample)
    target = max(counts, key=counts.get) if total_sample else "unknown"
    confidence = counts.get(target, 0) / total_sample if total_sample else 0.0
    # A date/contact name still declares review intent when some tokens are invalid.
    if (
        any(t in name for t in ("date", "timestamp", "released"))
        and not pd.api.types.is_numeric_dtype(series)
        and not name.endswith("_time")
    ):
        target = "date"
    elif "email" in name:
        target = "email"
    elif any(t in name for t in ("phone", "mobile", "fax")):
        target = "phone"
    elif confidence < threshold:
        target = "text"
    if target == "text":
        unique_ratio = (
            sample.astype(str).nunique() / total_sample if total_sample else 0
        )
        target = (
            "free_text"
            if unique_ratio >= 0.8
            or any(t in name for t in ("note", "comment", "description", "address"))
            else "category"
        )
    return {
        "target_type": target,
        "confidence": confidence,
        "valid_count": counts.get(target, counts.get("text", 0)),
        "invalid_count": total_sample - counts.get(target, counts.get("text", 0)),
        "null_count": int(series.isna().sum()),
        "convertible_count": 0,
        "unconvertible_count": total_sample - counts.get(target, counts.get("text", 0)),
    }
