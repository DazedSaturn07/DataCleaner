"""Conservative parsers shared by cleaning and export validation."""

import re
import unicodedata
from decimal import Decimal, InvalidOperation
from numbers import Number
import math

import pandas as pd


def normalize_header(value):
    text = unicodedata.normalize("NFC", str(value)).strip().lower()
    text = "".join(
        c if c == "_" or unicodedata.category(c)[0] in {"L", "N", "M"} else "_"
        for c in text
    )
    return re.sub("_+", "_", text).strip("_") or "column"


def unique_headers(values):
    """Avoid collisions even when a source already contains suffixed names."""
    reserved = set()
    result = []
    for value in values:
        base = normalize_header(value)
        candidate = base
        suffix = 1
        while candidate in reserved:
            candidate = f"{base}_{suffix}"
            suffix += 1
        reserved.add(candidate)
        result.append(candidate)
    return result


def is_identifier(name, series=None):
    tokens = set(re.split(r"[^\w]+|_", str(name).lower()))
    if tokens & {
        "id",
        "uuid",
        "guid",
        "key",
        "code",
        "sku",
        "zip",
        "postal",
        "phone",
        "mobile",
        "fax",
        "account",
        "invoice",
    }:
        return True
    if series is not None:
        return series.dropna().astype(str).str.match(r"^0\d+$").any()
    return False


def parse_number(value, decimal_separator=".", thousands_separator=","):
    """Parse a whole token; never extract digits from arbitrary text or guess OCR."""
    if pd.isna(value):
        return None
    if isinstance(value, Number) and not isinstance(value, bool):
        return value if math.isfinite(value) else None
    text = str(value).strip()
    if decimal_separator == thousands_separator:
        raise ValueError("Decimal and thousands separators must differ")
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1].strip()
    if thousands_separator and thousands_separator in text:
        # Accept conventional or Indian grouping, never arbitrary punctuation.
        signless = text.lstrip("+-")
        if (
            decimal_separator in signless
            and thousands_separator in signless.split(decimal_separator, 1)[1]
        ):
            return None
        whole = signless.split(decimal_separator)[0]
        parts = whole.split(thousands_separator)
        western = bool(re.fullmatch(r"\d{1,3}", parts[0])) and all(
            re.fullmatch(r"\d{3}", p) for p in parts[1:]
        )
        indian = (
            bool(re.fullmatch(r"\d{1,2}", parts[0]))
            and len(parts) > 2
            and all(re.fullmatch(r"\d{2}", p) for p in parts[1:-1])
            and bool(re.fullmatch(r"\d{3}", parts[-1]))
        )
        if not (western or indian):
            return None
        text = text.replace(thousands_separator, "")
    text = text.replace(decimal_separator, ".")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text):
        return None
    try:
        number = Decimal(text)
        if not number.is_finite():
            return None
        # Keep high precision values as text rather than rounding them to float.
        if len(number.as_tuple().digits) > 15:
            return None
        return (
            int(number)
            if number == number.to_integral_value() and -(2**63) <= number < 2**63
            else float(number)
        )
    except (InvalidOperation, OverflowError):
        return None


def looks_like_date(value):
    if isinstance(value, (pd.Timestamp,)):
        return True
    text = str(value).strip()
    return bool(
        re.search(
            r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|[A-Za-z]{3,}\s+\d{1,2}.*\d{4}|\d{1,2}\s+[A-Za-z]{3,}.*\d{4}",
            text,
        )
    )


def parse_date(value, dayfirst=None, date_format=None):
    """Require a date shape; retain ambiguous day/month and two-digit years."""
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value
    text = str(value).strip()
    if not date_format:
        if not looks_like_date(text):
            return None
        match = re.match(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2}|\d{4})(?:\D|$)", text)
        if match:
            a, b, year = match.groups()
            if len(year) == 2 or (
                dayfirst is None and int(a) <= 12 and int(b) <= 12 and a != b
            ):
                return None
    try:
        return pd.to_datetime(
            text,
            format="mixed"
            if re.match(r"^\d{4}-\d{2}-\d{2}", text)
            else date_format or "mixed",
            dayfirst=bool(dayfirst),
            errors="raise",
        )
    except (ValueError, TypeError, OverflowError):
        return None


def schema_fingerprint(df):
    """Order and dtypes matter to a trained model; use an unambiguous encoding."""
    import hashlib
    import json

    schema = [(str(name), str(dtype)) for name, dtype in zip(df.columns, df.dtypes)]
    return hashlib.sha256(json.dumps(schema, ensure_ascii=False).encode()).hexdigest()[
        :16
    ]
