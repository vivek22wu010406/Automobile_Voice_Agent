"""Checks that numeric facts the agent is about to speak come from this conversation's tool results.

A tool having run in a turn does not make every number in the reply verified: the lookup may have
failed, returned only part of the data, or the model may add a figure from its own memory (an EMI, an
engine size, a price for a model it never looked up). Before a sentence is spoken, every number that
carries a price or specification unit is matched against the numbers in the tool results, the tool
inputs and the customer's own words in the session history. A sentence with a figure found in none of
them is not spoken.

Only figures with a unit are checked, so phone-number read-backs, dates and times are never affected.
Rounding is allowed to the precision the agent spoke ("about 12.7 lakh" matches 12,74,312).
"""

from __future__ import annotations

import bisect
from collections.abc import Iterable
from dataclasses import dataclass
import re
from typing import Any

_NUM = r"(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_CURRENCY_PREFIX = r"(₹|\brs\.?|\binr\b|\brupees?\b)"
_UNIT = (
    r"(lakhs?|lacs?|लाख|లక్షలు|లక్ష|crores?|करोड़|కోట్లు|rupees?|rs\b|kmpl|km/l|km|bhp|ps\b|nm\b|cc\b|kwh|"
    r"litres?|liters?|l\b|%|percent|airbags?|seater|seats)"
)
_CLAIM = re.compile(
    rf"(?:{_CURRENCY_PREFIX}\s*)?{_NUM}(?:\s*(?:to|and|or|-|–)\s*{_NUM})?\s*-?\s*{_UNIT}?",
    re.IGNORECASE,
)
_ANY_NUMBER = re.compile(r"\d+(?:\.\d+)?")

_LAKH = ("lakh", "lac", "लाख", "లక్ష")
_CRORE = ("crore", "करोड़", "కోట్లు")
_LITRE = ("litre", "liter", "l")

_WORD_NUMBERS = {
    w: i for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen".split()
    )
}
_TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}


@dataclass(frozen=True)
class Claim:
    text: str
    candidates: tuple[tuple[float, float], ...]  # (value, tolerance): any match grounds the claim


def _value(raw: str) -> tuple[float, int]:
    clean = raw.replace(",", "")
    decimals = len(clean.split(".", 1)[1]) if "." in clean else 0
    return float(clean), decimals


def _place_tolerance(number: float, decimals: int) -> float:
    """Half a unit of the last digit spoken: '12.7' -> 0.05, '13' -> 0.5, '12,74,000' -> 500."""
    if decimals:
        return 0.5 * 10 ** -decimals
    digits = str(int(number))
    trailing_zeros = len(digits) - len(digits.rstrip("0")) if number else 0
    return 0.5 * 10 ** trailing_zeros


def extract_claims(sentence: str) -> list[Claim]:
    """Figures with a price or specification unit in `sentence`, as candidate values in catalog units."""
    claims: list[Claim] = []
    for m in _CLAIM.finditer(sentence):
        prefix, first, second, unit = m.group(1), m.group(2), m.group(3), (m.group(4) or "").lower()
        if not unit and not prefix:
            continue
        for raw in (first, second):
            if raw is None:
                continue
            number, decimals = _value(raw)
            tol = _place_tolerance(number, decimals)
            if unit.startswith(_LAKH):
                candidates = ((number * 1e5, tol * 1e5),)
            elif unit.startswith(_CRORE):
                candidates = ((number * 1e7, tol * 1e7),)
            elif unit in _LITRE or unit.startswith(_LITRE[:2]):
                candidates = ((number * 1000, tol * 1000), (number, tol))  # engine cc or litres
            else:
                candidates = ((number, tol),)
            claims.append(Claim(text=m.group(0).strip(), candidates=candidates))
    return claims


def _word_numbers(text: str) -> list[float]:
    words = re.findall(r"[a-z]+", text.lower())
    found: list[float] = []
    i = 0
    while i < len(words):
        w = words[i]
        if w in _TENS:
            n = _TENS[w]
            if i + 1 < len(words) and words[i + 1] in _WORD_NUMBERS and _WORD_NUMBERS[words[i + 1]] < 10:
                n += _WORD_NUMBERS[words[i + 1]]
                i += 1
            found.append(float(n))
        elif w in _WORD_NUMBERS:
            found.append(float(_WORD_NUMBERS[w]))
        i += 1
    return found


class FactCorpus:
    """Numbers the agent may state: tool results and inputs, and what the customer said."""

    def __init__(self, numbers: Iterable[float]) -> None:
        self._sorted = sorted(set(numbers))

    @classmethod
    def from_messages(cls, messages: list[dict[str, Any]]) -> "FactCorpus":
        numbers: list[float] = []
        for msg in messages:
            content = msg.get("content")
            if msg.get("role") == "user" and isinstance(content, str):
                # The customer's own figures may be repeated back ("under 15 lakh", "a 5-seater").
                said = [float(n) for n in _ANY_NUMBER.findall(content.replace(",", ""))] + _word_numbers(content)
                numbers.extend(n * scale for n in said for scale in (1, 1e3, 1e5, 1e7))
                continue
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_result":
                    raw = block.get("content")
                    text = raw if isinstance(raw, str) else str(raw)
                elif block.get("type") == "tool_use":
                    text = str(block.get("input") or "")
                else:
                    continue
                numbers.extend(float(n) for n in _ANY_NUMBER.findall(text))  # JSON numbers have no commas
        return cls(numbers)

    def supports(self, value: float, tolerance: float) -> bool:
        lo = bisect.bisect_left(self._sorted, value - tolerance - 1e-9)
        return lo < len(self._sorted) and self._sorted[lo] <= value + tolerance + 1e-9


def unsupported_claims(sentence: str, corpus: FactCorpus) -> list[str]:
    """The figures in `sentence` that no tool result, tool input or customer statement supports."""
    return [
        claim.text
        for claim in extract_claims(sentence)
        if not any(corpus.supports(value, tol) for value, tol in claim.candidates)
    ]
