"""Make the values that claims state comparable — plain code, no LLM.

    "USD 4.8 billion" == "$4,800 million"      "35%" != "40 percent"      "FY2024" -> period "2024"

Used by the conflict check (app/research/conflicts.py) to decide whether two claims give the same value,
whether they cover the same period, and whether every number a claim states really appears in its quote.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Scale words, longest first so "lakh crore" wins over "lakh" and "crore".
_SCALES = (
    ("lakh crore", 1e12),
    ("trillion", 1e12),
    ("billion", 1e9),
    ("million", 1e6),
    ("thousand", 1e3),
    ("crore", 1e7),
    ("lakh", 1e5),
    ("tn", 1e12),
    ("bn", 1e9),
    ("mn", 1e6),
    ("b", 1e9),
    ("m", 1e6),
    ("k", 1e3),
)
_CURRENCIES = (
    ("us$", "USD"),
    ("usd", "USD"),
    ("$", "USD"),
    ("eur", "EUR"),
    ("€", "EUR"),
    ("gbp", "GBP"),
    ("£", "GBP"),
    ("inr", "INR"),
    ("rs.", "INR"),
    ("rs", "INR"),
    ("₹", "INR"),
    ("jpy", "JPY"),
    ("¥", "JPY"),
)
_NUMBER = re.compile(r"(?<![\w.])[-−]?\d[\d,]*(?:\.\d+)?")
_YEAR = re.compile(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)")
_PERCENT = re.compile(r"%|\bper ?cent\b|\bpercentage points?\b|\bpp\b", re.IGNORECASE)
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_QUARTER = re.compile(r"\bq([1-4])\b", re.IGNORECASE)
_WORDS = re.compile(r"[a-z0-9]+")
_FILLER = {
    "a",
    "an",
    "the",
    "of",
    "in",
    "on",
    "for",
    "to",
    "and",
    "or",
    "by",
    "about",
    "around",
    "roughly",
    "approximately",
    "approx",
    "nearly",
    "almost",
    "some",
    "over",
    "under",
    "more",
    "than",
    "less",
    "least",
    "at",
    "up",
    "is",
    "was",
    "were",
    "be",
    "been",
    "its",
    "their",
    "per",
    "year",
    "annual",
    "annually",
}
STANCES = ("up", "down", "steady", "yes", "no")
OPPOSITE = {("up", "down"), ("up", "steady"), ("down", "steady"), ("yes", "no")}

TOLERANCE = 0.02  # 1.1 million and 1.12 million are the same figure, rounded


@dataclass(frozen=True)
class Value:
    kind: str  # "percent" | "money" | "number" | "date" | "text" | "none"
    amount: float | None
    unit: str  # "%", "USD", "", ... (for dates: "YYYY" or "YYYY-MM")
    text: str  # normalised words, used to compare text values


def numbers_in(text: str) -> set[str]:
    """Every number written in `text`, normalised: "1,200" -> "1200", "−3" -> "-3", "4.50" -> "4.5"."""
    found = set()
    for raw in _NUMBER.findall(text):
        clean = raw.replace(",", "").replace("−", "-")
        if "." in clean:
            clean = clean.rstrip("0").rstrip(".")
        found.add(clean)
    return found


def grounded(value: str, quote: str) -> bool:
    """True when every number in `value` also appears in `quote` (a value cannot add figures its quote lacks)."""
    return numbers_in(value) <= numbers_in(quote)


def _currency(text: str) -> str:
    lowered = text.lower()
    for mark, code in _CURRENCIES:
        if mark in ("$", "€", "£", "₹", "¥"):
            if mark in lowered:
                return code
        elif re.search(rf"(?<![a-z]){re.escape(mark)}(?![a-z])", lowered):
            return code
    return ""


def _scale(text: str, after: str) -> float:
    """The scale word right after a number ("4.8 billion", "4.8bn")."""
    lowered = after.lower().lstrip()
    for word, factor in _SCALES:
        if re.match(rf"{re.escape(word)}(?![a-z])", lowered):
            return factor
    return 1.0


def _date(text: str) -> str:
    lowered = text.lower()
    years = _YEAR.findall(text)
    if not years:
        return ""
    month = next((i for i, m in enumerate(_MONTHS, 1) if re.search(rf"\b{m}[a-z]*\b", lowered)), 0)
    return f"{years[0]}-{month:02d}" if month else years[0]


def _words(text: str) -> str:
    return " ".join(w for w in _WORDS.findall(text.lower()) if w not in _FILLER)


def parse_value(raw: str) -> Value:
    """Read a claim's value ("USD 4.8 billion", "35%", "March 2023", "no change")."""
    text = raw.strip()
    if not text:
        return Value("none", None, "", "")
    numbers = list(_NUMBER.finditer(text))
    # A value that is only a year or a month and year is a date, not an amount.
    if (
        numbers
        and all(_YEAR.fullmatch(m.group().replace(",", "")) for m in numbers)
        and not _PERCENT.search(text)
        and not _currency(text)
    ):
        return Value("date", None, _date(text), _words(text))
    if not numbers:
        return Value("text", None, "", _words(text))
    first = numbers[0]
    amount = float(first.group().replace(",", "").replace("−", "-"))
    if _PERCENT.search(text):
        return Value("percent", amount, "%", _words(text))
    amount *= _scale(text, text[first.end() :])
    currency = _currency(text)
    if currency:
        return Value("money", amount, currency, _words(text))
    # the unit is whatever words follow the number ("units", "employees"), minus the scale word
    unit = " ".join(w for w in _words(text[first.end() :]).split() if w not in {s for s, _ in _SCALES})
    return Value("number", amount, unit[:40], _words(text))


def same_value(a: Value, b: Value) -> bool:
    """Could these two values be the same figure? (Unit-aware, allows rounding.) Unknown kinds never clash."""
    if a.kind == "none" or b.kind == "none":
        return True
    if a.kind != b.kind:
        # "35%" and "35 percent of firms" parse alike; "35%" against "USD 4 billion" is not the same thing,
        # but it is not a contradiction either: different measures belong in different groups.
        return a.text == b.text
    if a.kind == "date":
        return a.unit.startswith(b.unit) or b.unit.startswith(a.unit)
    if a.kind == "text":
        return a.text == b.text or a.text in b.text or b.text in a.text
    if a.unit and b.unit and a.unit != b.unit and a.kind != "number":
        return False  # USD against EUR: never call these equal (no exchange rates are guessed)
    assert a.amount is not None and b.amount is not None
    if a.amount == b.amount:
        return True
    larger = max(abs(a.amount), abs(b.amount))
    return abs(a.amount - b.amount) <= TOLERANCE * larger


def ratio(a: Value, b: Value) -> float:
    """How far apart two amounts are (2.0 = one is double the other). 1.0 when not comparable."""
    if a.amount is None or b.amount is None or not a.amount or not b.amount:
        return 1.0
    small, large = sorted((abs(a.amount), abs(b.amount)))
    return large / small if small else 1.0


def parse_period(raw: str) -> str:
    """Normalise a period: "FY2024" -> "2024", "2025 to 2033" -> "2025-2033", "Q1 2024" -> "2024-q1", "" -> ""."""
    years = sorted(set(_YEAR.findall(raw)))
    if not years:
        return ""
    quarter = _QUARTER.search(raw)
    if len(years) == 1:
        return f"{years[0]}-q{quarter.group(1)}" if quarter else years[0]
    return f"{years[0]}-{years[-1]}"


def periods_differ(a: str, b: str) -> bool:
    """True only when both periods are known and they are different ("" means "not stated")."""
    return bool(a and b and a != b)


def parse_stance(raw: str) -> str:
    stance = raw.strip().lower()
    return stance if stance in STANCES else ""


def stances_clash(a: str, b: str) -> bool:
    return (a, b) in OPPOSITE or (b, a) in OPPOSITE


def normalise_scope(raw: str) -> str:
    return _words(raw)


def subject(entity: str, metric: str) -> str:
    """The thing a claim is about, used to group claims: "UK four-day week trial" + "productivity"."""
    return _words(f"{entity} {metric}")
