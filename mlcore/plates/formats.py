"""Pakistani number-plate text rules. Pure Python: no numpy/cv2/torch imports."""
from __future__ import annotations

import re

_STOP_WORDS = frozenset(
    {"PUNJAB", "SINDH", "ICT", "ISLAMABAD", "KP", "KPK", "BALOCHISTAN", "GOVT", "PAKISTAN"}
)
_TO_LETTER = str.maketrans({"0": "O", "1": "I", "8": "B", "5": "S", "2": "Z"})
_TO_DIGIT = str.maketrans({"O": "0", "I": "1", "B": "8", "S": "5", "Z": "2"})

# re.ASCII throughout: a Unicode \d would accept Arabic-Indic and other
# non-ASCII digits, and a plate core is ASCII A-Z0-9 only.
_STANDARD = re.compile(r"^([A-Z]{2,4})(\d{1,4})$", re.ASCII)
_LOOSE = re.compile(r"^[A-Z0-9]{2,10}$", re.ASCII)
_BIKE_TWO_ROW = re.compile(r"^([A-Z]{2,4})(\d{2})([A-Z])(\d{1,4})$", re.ASCII)
_TRAILING_YEAR = re.compile(r"^([A-Z]{2,4})(\d{3,4})(\d{2})$", re.ASCII)
_LEADING_YEAR = re.compile(r"^(\d{2})([A-Z]{2,4}\d{1,4})$", re.ASCII)


def normalise(raw: str) -> str:
    """Uppercase, drop province/decorative words, keep only A-Z and 0-9."""
    tokens = re.split(r"[^A-Za-z0-9]+", raw.upper(), flags=re.ASCII)
    return "".join(t for t in tokens if t and t not in _STOP_WORDS)


_TWO_ROW_ANY = re.compile(r"^([A-Z]{2,4})(\d{2})([A-Z]?)(\d{3,4})$", re.ASCII)


def split_year(text: str, layout: str | None = None) -> tuple[str, str | None]:
    """Separate a registration-year marker from the plate core.

    layout: "two_row" (year follows the letter block), "one_row" (trailing or
    leading year only) or None (suffix-letter bike rule, trailing, leading).
    """
    if layout == "two_row":
        m = _TWO_ROW_ANY.match(text)
        if m:
            letters, year, letter, digits = m.groups()
            return letters + letter + digits, year
        return text, None
    if layout != "one_row":
        m = _BIKE_TWO_ROW.match(text)
        if m:
            letters, year, letter, digits = m.groups()
            return letters + letter + digits, year
    m = _TRAILING_YEAR.match(text)
    if m:
        letters, digits, year = m.groups()
        return letters + digits, year
    m = _LEADING_YEAR.match(text)
    if m:
        return m.group(2), m.group(1)
    return text, None


def fix_confusions(core: str) -> str:
    """Positional OCR confusion repair: digits-for-letters in the letter block,
    letters-for-digits in the digit block. Already-standard plates are returned
    unchanged; otherwise the letter/digit boundary (2..4 letters) needing the
    fewest substitutions wins (ties: 3, 2, 4). No match -> input unchanged."""
    if _STANDARD.match(core):
        return core
    best: tuple[int, str] | None = None
    for boundary in (3, 2, 4):
        if boundary >= len(core):
            continue
        candidate = core[:boundary].translate(_TO_LETTER) + core[boundary:].translate(_TO_DIGIT)
        if not _STANDARD.match(candidate):
            continue
        changes = sum(a != b for a, b in zip(core, candidate))
        if best is None or changes < best[0]:
            best = (changes, candidate)
    return best[1] if best else core


def plausibility(core: str) -> float:
    if _STANDARD.match(core):
        return 1.0
    if _LOOSE.match(core) and any(c.isalpha() for c in core) and any(c.isdigit() for c in core):
        return 0.5
    return 0.0


def display(core: str) -> str:
    m = _STANDARD.match(core)
    return f"{m.group(1)}-{m.group(2)}" if m else core
