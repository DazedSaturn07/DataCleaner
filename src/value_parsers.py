import unicodedata
from typing import Optional

# Mapping from word to numbers
WORD_TO_NUM = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

MULTIPLIERS = {
    "hundred": 100,
    "thousand": 1_000,
    "lakh": 100_000,
    "crore": 10_000_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}


def _mojibake_score(text: str) -> int:
    """Score common UTF-8-as-Latin-1/CP1252 mojibake markers."""
    markers = ("Ã", "Â", "â€™", "â€œ", "â€", "�")
    return sum(text.count(marker) for marker in markers)


def _repair_utf8_mojibake(text: str) -> str:
    """
    Repair common text decoded as Latin-1/CP1252 instead of UTF-8.

    Example: "piÃ¹" -> "più". The repair is only accepted when it reduces
    visible mojibake markers, so ordinary text is left alone.
    """
    if not isinstance(text, str) or _mojibake_score(text) == 0:
        return text

    best = text
    best_score = _mojibake_score(text)

    for encoding in ("latin1", "cp1252"):
        try:
            candidate = text.encode(encoding).decode("utf-8")
        except UnicodeError:
            continue

        candidate_score = _mojibake_score(candidate)
        if candidate_score < best_score:
            best = candidate
            best_score = candidate_score

    return best


def parse_english_number(text: str) -> Optional[float]:
    """
    Parses English word numbers into numeric values.
    Supports basic numbers, lakh, crore, multipliers.
    Returns None if parsing fails.
    """
    if not isinstance(text, str):
        return None

    # Clean string: lowercase, remove commas and hyphens
    cleaned = text.lower().replace(",", "").replace("-", " ").strip()
    # remove common currency words
    for cur in ["usd", "rupees", "rs", "dollars", "euro", "euros"]:
        cleaned = cleaned.replace(cur, "")
    cleaned = cleaned.strip()

    if not cleaned:
        return None

    words = cleaned.split()
    total = 0.0
    current = 0.0

    valid_word_found = False

    for word in words:
        if word in WORD_TO_NUM:
            current += WORD_TO_NUM[word]
            valid_word_found = True
        elif word in MULTIPLIERS:
            # If current is 0, it means something like "thousand" -> treat as "one thousand"
            if current == 0:
                current = 1
            current *= MULTIPLIERS[word]
            # Add to total if it's a large multiplier (thousand, lakh, etc.)
            total += current
            current = 0
            valid_word_found = True
        elif word == "and":
            continue
        else:
            # Try to parse as numeric decimal (e.g., "2.5")
            try:
                current += float(word)
                valid_word_found = True
            except ValueError:
                # If there's an unrecognizable word, fail parsing
                return None

    total += current
    if valid_word_found:
        return total
    return None


def parse_spoken_digits(text: str) -> Optional[str]:
    """
    Convert spoken digit strings (e.g. 'nine eight three') to digit string '983'.
    Returns None if it doesn't look like a spoken digit string.
    """
    if not isinstance(text, str):
        return None

    cleaned = text.lower().replace("-", " ").strip()
    words = cleaned.split()
    if not words:
        return None

    digits = []
    for word in words:
        # Handle words like "+1" or "+"
        if word.startswith("+"):
            digits.append("+")
            word = word[1:]
            if not word:
                continue

        if word in WORD_TO_NUM and WORD_TO_NUM[word] <= 9:
            digits.append(str(WORD_TO_NUM[word]))
        elif word.isdigit():
            digits.append(word)
        elif word == "plus":
            if "+" not in digits:
                digits.insert(0, "+")
        else:
            # Not a purely spoken digit sequence
            return None

    return "".join(digits)


def repair_unicode(text: str) -> str:
    """
    Normalizes unicode, removes zero-width spaces and control chars.
    """
    if not isinstance(text, str):
        return text

    text = _repair_utf8_mojibake(text)

    # Normalize to NFKC
    normalized = unicodedata.normalize("NFC", text)

    # Remove control characters and zero width spaces (Cf and Cc categories)
    # But keep newlines and tabs
    clean_chars = []
    for char in normalized:
        if char in ("\n", "\r", "\t"):
            clean_chars.append(char)
        else:
            cat = unicodedata.category(char)
            if cat not in ("Cc", "Cs") and char not in {"\u200b", "\ufeff"}:
                clean_chars.append(char)

    return "".join(clean_chars).strip()
