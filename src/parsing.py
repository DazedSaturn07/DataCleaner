"""Conservative parsers shared by cleaning, profiling, models and export validation."""

import hashlib
import json
import math
import re
import unicodedata
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from numbers import Number

import pandas as pd

IDENTIFIER_TOKENS = {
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
}
CONTACT_NAME_HINTS = ("phone", "mobile", "fax")
DATE_NAME_HINTS = ("date", "timestamp", "released")

_MONTH = (
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?"
    r"|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b\.?"
)
_DATE_SHAPE = re.compile(
    # 2024-01-31, 2024/1/31, 31-01-2024, 01/31/24 (no extra digits on either side)
    r"(?<!\d)(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.](?:\d{4}|\d{2}))(?!\d)"
    # January 5, 2024 / Jan 5th 2024
    rf"|{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}"
    # 5 January 2024 / 15-Mar-2024
    rf"|(?<!\d)\d{{1,2}}(?:st|nd|rd|th)?[\s-]+{_MONTH}[\s,-]+\d{{2,4}}(?!\d)",
    re.IGNORECASE,
)
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")
_CLOCK = re.compile(
    r"(?:[Tt]\d{2}(?=[:+\-Zz\d]|$)|\b\d{1,2}:\d{2}\b|\b\d{1,2}\s*[ap]m\b)",
    re.IGNORECASE,
)
_NUMBER_TOKEN = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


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


def name_has_hint(name, hints):
    """True when a column label contains one of the given lower-case hints."""
    lowered = str(name or "").lower()
    return any(hint in lowered for hint in hints)


def is_identifier(name, series=None):
    tokens = set(re.split(r"[^\w]+|_", str(name).lower()))
    if tokens & IDENTIFIER_TOKENS:
        return True
    if series is not None:
        return bool(series.dropna().astype(str).str.match(r"^0\d+$").any())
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
    if not _NUMBER_TOKEN.fullmatch(text):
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
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return True
    return bool(_DATE_SHAPE.search(str(value).strip()))


def has_explicit_time(value):
    """Check the source before parsing can supply an implicit midnight."""
    return isinstance(value, datetime) or (
        isinstance(value, str) and bool(_CLOCK.search(value))
    )


def date_share(series, sample_size=1000):
    """Share of non-null sampled values that have a date shape."""
    sample = series.dropna().head(sample_size)
    if sample.empty:
        return 0.0
    return float(sample.map(looks_like_date).mean())


def parse_date(value, dayfirst=None, date_format=None):
    """Require a date shape; retain ambiguous day/month and two-digit years."""
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value
    if isinstance(value, (datetime, date)):
        return pd.Timestamp(value)
    text = str(value).strip()
    iso = bool(_ISO_DATE.match(text))
    if not date_format and not iso:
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
        if iso:
            return pd.to_datetime(text, format="ISO8601", errors="raise")
        return pd.to_datetime(
            text, format=date_format or "mixed", dayfirst=bool(dayfirst), errors="raise"
        )
    except (ValueError, TypeError, OverflowError):
        return None


def schema_fingerprint(df):
    """Identify a table layout by its normalized column names.

    Dtypes are deliberately excluded: a dirty file usually keeps a few invalid
    tokens, so its cleaned dtypes differ from the clean training data that has
    the same columns. Models select their features by name.
    """
    names = sorted({normalize_header(name) for name in df.columns})
    payload = json.dumps(names, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]
