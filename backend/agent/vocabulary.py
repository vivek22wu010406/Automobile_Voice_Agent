"""Domain vocabulary for speech recognition: STT key terms, a context prompt, and transcript repair.

Speech recognition mishears domain words ("Ameerpet" -> "a mere pet", "Exter" -> "Xtra"). Three
layers address this, from cheapest to safest:

1. `build_stt_keyterms` / `build_stt_prompt` bias Sarvam toward the dealership vocabulary.
2. `TranscriptNormalizer` repairs known mishearings in the final transcript before Claude sees it.
   Every rule is a specific, observed or phonetically close pattern; plain English words ("extra",
   "venue", "aura") are only rewritten when the words around them show a car is meant.
3. Tools resolve near-miss model names (`resolve_model_name`) and say so in their result, so the
   agent names the model it actually looked up instead of saying the car does not exist.

Nothing here saves data: corrected text still goes through the agent, which confirms customer details.
"""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import logging
import re
from collections.abc import Iterable

logger = logging.getLogger(__name__)

HYUNDAI_MODELS: tuple[str, ...] = (
    "Creta",
    "Creta N Line",
    "Creta Electric",
    "Venue",
    "Venue N Line",
    "Exter",
    "Aura",
    "Verna",
    "Alcazar",
    "i20",
    "i20 N Line",
    "Grand i10 Nios",
    "Bayon",
    "IONIQ 5",
    "Tucson",
)

# Hyderabad localities callers commonly name (Bharat Hyundai's catchment). Extend via settings.
HYDERABAD_LOCALITIES: tuple[str, ...] = (
    "Hyderabad",
    "Secunderabad",
    "Ameerpet",
    "Kukatpally",
    "Madhapur",
    "Miyapur",
    "Gachibowli",
    "Kondapur",
    "Begumpet",
    "Banjara Hills",
    "Jubilee Hills",
    "Hitech City",
    "Dilsukhnagar",
    "LB Nagar",
    "Uppal",
    "Mehdipatnam",
    "Panjagutta",
    "Somajiguda",
    "Kompally",
    "Manikonda",
)

_DOMAIN_TERMS: tuple[str, ...] = (
    "on-road",
    "ex-showroom",
    "lakh",
    "EMI",
    "test drive",
    "CNG",
    "DCT",
    "IVT",
    "AMT",
    "turbo",
    "SX(O)",
)

# Sarvam accepts up to 50 key terms per stream.
_MAX_KEYTERMS = 50


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(item.strip())
    return out


def build_stt_keyterms(
    dealership_name: str = "",
    model_names: Iterable[str] = (),
    localities: Iterable[str] = HYDERABAD_LOCALITIES,
    extra: Iterable[str] = (),
) -> list[str]:
    """Key terms that bias recognition, most important first (the list is capped at 50)."""
    terms = _dedupe(
        [dealership_name, "Hyundai", *model_names, *HYUNDAI_MODELS, *extra, *localities, *_DOMAIN_TERMS]
    )
    return terms[:_MAX_KEYTERMS]


def build_stt_prompt(dealership_name: str, city: str = "", model_names: Iterable[str] = ()) -> str:
    """Short context description for the recognizer (what the call is about)."""
    models = ", ".join(_dedupe([*model_names, *HYUNDAI_MODELS])[:12])
    where = f" in {city}" if city else " in Hyderabad"
    return (
        f"Phone call to {dealership_name or 'a Hyundai showroom'}{where}. Customers ask about Hyundai cars "
        f"such as {models}, prices in lakhs, variants, test drives, and give their name, area and "
        "10-digit mobile number. Speech may mix English, Telugu and Hindi."
    )


@dataclass(frozen=True)
class _Rule:
    pattern: re.Pattern[str]
    replacement: str
    label: str


# Car words that mark an ambiguous everyday word as a model name.
_CAR_CONTEXT = (
    r"(?:automatic|manual|amt|dct|ivt|cvt|cng|petrol|diesel|turbo|price|prices|on[- ]road|ex[- ]showroom|"
    r"variant|variants|model|top|base|mileage|test\s*drive|car|suv|sedan|hatchback|booking|emi|colou?rs?|"
    r"vs|versus|or|and|compare|ka|ki|ke|lo|dhara|rate)"
)


def _rule(pattern: str, replacement: str, label: str) -> _Rule:
    return _Rule(re.compile(pattern, re.IGNORECASE), replacement, label)


_RULES: tuple[_Rule, ...] = (
    # Models
    _rule(r"\b(?:x\s?tra|xter|x\s?ter|exeter|ex\s+ter|ekster|exter)\b", "Exter", "model"),
    _rule(r"(?:(?<=\bhyundai )|(?<=\bthe ))extra\b(?=\s+" + _CAR_CONTEXT + r"\b)", "Exter", "model"),
    _rule(r"\bextra\b(?=\s+(?:automatic|manual|amt|cng|petrol|turbo|on[- ]road|ex[- ]showroom|variant|test\s*drive|suv)\b)",
          "Exter", "model"),
    _rule(r"\b(?:kreta|krita|creata|kretta|crayta)\b", "Creta", "model"),
    _rule(r"\b(?:al\s?kazar|alcazaar|alcatraz|alkasar|al\s+cazar)\b", "Alcazar", "model"),
    _rule(r"\b(?:werna|vernaa)\b", "Verna", "model"),
    _rule(r"\bvarna\b(?=\s+" + _CAR_CONTEXT + r"\b)", "Verna", "model"),
    _rule(r"\b(?:grand\s+)?(?:i|eye|ai)\s*-?\s*(?:ten|10)\s+n?ios\b", "Grand i10 Nios", "model"),
    _rule(r"\bgrand\s+(?:i|eye|ai)\s*-?\s*(?:ten|10)\b", "Grand i10", "model"),
    _rule(r"\b(?:eye|ai)\s*-?\s*(?:twenty|20)\b", "i20", "model"),
    _rule(r"\bi\s*-?\s*twenty\b", "i20", "model"),
    _rule(r"\b(?:ionic|iconic|ioniq)\s*(?:five|5)\b", "IONIQ 5", "model"),
    _rule(r"\b(?:venu|wenue)\b", "Venue", "model"),
    # Hyderabad localities
    _rule(r"\b(?:a\s+mere|a\s+mare|a\s+meer|a\s+mir|amee?r|amir)\s*p(?:e|i|ee)th?\b", "Ameerpet", "location"),
    _rule(r"\b(?:kukat\s*pally|kukkat\s*pally|kukat\s*palli|kookatpally)\b", "Kukatpally", "location"),
    _rule(r"\b(?:madha\s+pur|madapur|maadhapur)\b", "Madhapur", "location"),
    _rule(r"\b(?:miya\s+pur|mia\s*pur|miyaa\s*pur)\b", "Miyapur", "location"),
    _rule(r"\b(?:gachi\s*bowli|gachi\s*bowl[ei]e?|gachibouli)\b", "Gachibowli", "location"),
    _rule(r"\b(?:konda\s+pur)\b", "Kondapur", "location"),
    _rule(r"\b(?:begum\s+pet|begampet)\b", "Begumpet", "location"),
    _rule(r"\b(?:secundrabad|sikandarabad|secunder\s+abad)\b", "Secunderabad", "location"),
    _rule(r"\b(?:dilsukh\s+nagar|dil\s*sukh\s*nagar)\b", "Dilsukhnagar", "location"),
    _rule(r"\b(?:l\.?\s?b\.?\s+nagar|el\s*bee\s+nagar)\b", "LB Nagar", "location"),
    _rule(r"\b(?:hi[- ]?tech|high[- ]tech|hitec)\s+city\b", "Hitech City", "location"),
    _rule(r"\b(?:mehdi\s+patnam|mehdipatanam)\b", "Mehdipatnam", "location"),
    _rule(r"\b(?:punjagutta|panja\s*gutta)\b", "Panjagutta", "location"),
    # Terms
    _rule(r"\bs\.?\s?u\.?\s?v\.?'?s\b", "SUVs", "term"),
    _rule(r"\bs\.\s?u\.\s?v\b\.?", "SUV", "term"),
    _rule(r"\bsu\s+versus\b(?=\s+(?:under|below|within|around|in|with|for)\b)", "SUVs", "term"),
    _rule(r"\b(?:lacs?|lakhs)\b", "lakh", "term"),
    _rule(r"\bd\.?\s?c\.?\s?t\b", "DCT", "term"),
    _rule(r"\bi\.?\s?v\.?\s?t\b", "IVT", "term"),
    _rule(r"\ba\.?\s?m\.?\s?t\b", "AMT", "term"),
    _rule(r"\bc\.?\s?n\.?\s?g\b", "CNG", "term"),
    _rule(r"\be\.?\s?m\.?\s?i\b", "EMI", "term"),
)


class TranscriptNormalizer:
    """Repairs known speech-recognition errors for dealership vocabulary in a final transcript."""

    def __init__(self, rules: tuple[_Rule, ...] = _RULES) -> None:
        self._rules = rules

    def normalize(self, text: str) -> tuple[str, list[dict[str, str]]]:
        """Return (repaired text, list of {"heard", "as", "kind"} corrections)."""
        corrections: list[dict[str, str]] = []
        out = text
        for rule in self._rules:
            def _sub(match: re.Match[str], rule: _Rule = rule) -> str:
                heard = match.group(0)
                if heard.lower() != rule.replacement.lower():
                    corrections.append({"heard": heard, "as": rule.replacement, "kind": rule.label})
                return rule.replacement

            out = rule.pattern.sub(_sub, out)
        if corrections:
            logger.info("[STT_NORMALIZED] corrections=%s", corrections)
        return out, corrections


_PRICE_WORDS = re.compile(
    r"\b(?:price|prices|pricing|cost|costs|on[- ]road|ex[- ]showroom|rate|how much|starting|kitna|kitne|kimat|"
    r"keemat|dhara|entha)\b|कीमत|प्राइस|ధర",
    re.IGNORECASE,
)
_COMPARE_WORDS = re.compile(r"\b(?:compare|comparison|vs|versus|better|difference|which one)\b", re.IGNORECASE)
_FUELS = {"petrol": "Petrol", "diesel": "Diesel", "cng": "CNG", "electric": "Electric"}


def find_model_mentions(text: str, model_names: Iterable[str]) -> list[str]:
    """Catalog models named in `text`, longest names first ("Creta N Line" before "Creta"), in order."""
    found: list[tuple[int, str]] = []
    taken: list[tuple[int, int]] = []
    for name in sorted(set(model_names), key=len, reverse=True):
        pattern = r"(?<![A-Za-z0-9])" + r"\s*".join(re.escape(part) for part in name.split()) + r"(?![A-Za-z0-9])"
        for m in re.finditer(pattern, text, re.IGNORECASE):
            if any(m.start() < end and start < m.end() for start, end in taken):
                continue
            taken.append((m.start(), m.end()))
            found.append((m.start(), name))
    ordered: list[str] = []
    for _, name in sorted(found):
        if name not in ordered:
            ordered.append(name)
    return ordered


def plan_prefetch(
    text: str,
    model_names: Iterable[str],
    context: dict[str, object] | None = None,
) -> list[tuple[str, dict[str, object]]]:
    """Lookups that a customer utterance unambiguously needs, decided without the LLM.

    High-precision patterns only: a price question naming exactly one model, a comparison naming two
    or more models, and (with `context`, the vehicle in focus) short follow-ups such as "what about the
    diesel?", "and the Exter?" or "how does it compare with the Venue?". Anything else returns [] and
    is left to Claude, so a miss costs nothing but the usual second call.
    """
    models = find_model_mentions(text, model_names)
    if len(models) >= 2 and _COMPARE_WORDS.search(text):
        return [("compare_vehicles", {"model_names": models[:3]})]
    if len(models) == 1 and _PRICE_WORDS.search(text) and not _COMPARE_WORDS.search(text):
        return [("get_vehicle_price", _with_fuel({"model_name": models[0]}, text))]
    if context:
        return _plan_followup(text, models, context)
    return []


# A short follow-up that leans on the previous answer: "what about ...", "how about ...", "and ...".
_FOLLOWUP_CUE = re.compile(r"^\W*(?:(?:ok(?:ay)?|so|then|and)\W+)?(?:what|how)\s+about\b|^\W*and\b", re.IGNORECASE)
_ATTRIBUTE_WORDS = re.compile(
    r"\b(?:petrol|diesel|cng|electric|automatic|auto|manual|amt|dct|ivt|cvt|turbo|top|base|cheapest)\b",
    re.IGNORECASE,
)
_FOLLOWUP_MAX_WORDS = 8
# Lookups a follow-up can repeat for another model / fuel; which one is decided by the previous lookup.
_REPEATABLE = ("get_vehicle_price", "get_vehicle_details", "check_vehicle_availability")
_FUEL_FILTERED = ("get_vehicle_price", "check_vehicle_availability")


def _fuel_in(text: str) -> str | None:
    fuels = [v for k, v in _FUELS.items() if re.search(rf"\b{k}\b", text, re.IGNORECASE)]
    return fuels[0] if len(fuels) == 1 else None


def _with_fuel(args: dict[str, object], text: str) -> dict[str, object]:
    fuel = _fuel_in(text)
    if fuel:
        args["fuel_type"] = fuel
    return args


def _plan_followup(text: str, models: list[str], context: dict[str, object]) -> list[tuple[str, dict[str, object]]]:
    if len(re.findall(r"\w+", text)) > _FOLLOWUP_MAX_WORDS:
        return []
    focus = context.get("model_name")
    last = context.get("last_lookup")
    cue = bool(_FOLLOWUP_CUE.search(text))
    if len(models) == 1 and _COMPARE_WORDS.search(text):
        # "How does it compare with the Venue?" -> the model in focus against the one just named.
        if focus and str(focus).lower() != models[0].lower():
            return [("compare_vehicles", {"model_names": [str(focus), models[0]]})]
        return []
    if len(models) == 1 and cue and last in _REPEATABLE:
        # "And the Exter?" -> the same kind of lookup for the newly named model (no stale filters).
        args: dict[str, object] = {"model_name": models[0]}
        return [(str(last), _with_fuel(args, text) if last in _FUEL_FILTERED else args)]
    if models or not focus:
        return []
    if _PRICE_WORDS.search(text):
        tool = "get_vehicle_price"
    elif (cue or len(re.findall(r"\w+", text)) <= 4) and _ATTRIBUTE_WORDS.search(text) and last in _REPEATABLE:
        tool = str(last)  # "What about the diesel?" -> repeat the previous lookup for the model in focus
    else:
        return []
    args = {"model_name": str(focus)}
    if tool in _FUEL_FILTERED:
        fuel = _fuel_in(text) or context.get("fuel_type")
        if fuel:
            args["fuel_type"] = fuel
    return [(tool, args)]


def _squash(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def resolve_model_name(query: str, known_models: Iterable[str]) -> str | None:
    """Closest catalog model for a misheard or misspelled name, or None when nothing is close.

    Only used after an exact/substring lookup found nothing, so a real model never gets rewritten.
    """
    models = list(known_models)
    if not query or not models:
        return None
    by_squash = {_squash(m): m for m in models}
    q = _squash(query)
    if q in by_squash:
        return by_squash[q]
    repaired, _ = TranscriptNormalizer().normalize(query)
    if _squash(repaired) in by_squash:
        return by_squash[_squash(repaired)]
    match = difflib.get_close_matches(q, list(by_squash), n=1, cutoff=0.72)
    return by_squash[match[0]] if match else None
