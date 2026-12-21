"""Which language a piece of text is in, judged by its script (speech recognition writes each language in its own)."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import re

_SCRIPTS = {
    "te": re.compile(r"[\u0C00-\u0C7F]"),
    "hi": re.compile(r"[\u0900-\u097F]"),
    "en": re.compile(r"[A-Za-z]"),
}
# Kept this short on purpose. Longer reminders (a full sentence, or instructions about tools) were measured
# to make Claude skip saving the customer's name or city more often, without improving the language.
_REPLY_STYLE = {
    "te": "Telugu (తెలుగు), in Telugu script.",
    "hi": "Hindi (हिन्दी), in Devanagari script.",
    "en": "English.",
}
# Added when the customer's words are in English letters, which Claude otherwise copies. Said in the language
# itself, because that is what makes Claude write it.
_OWN_SCRIPT = {
    "te": " సమాధానం మొత్తం తెలుగు లిపిలోనే ఇవ్వండి.",
    "hi": " पूरा जवाब देवनागरी लिपि में ही दें।",
}
# Shorter English messages ("Yes.", "Creta", "nine eight") do not show that the customer switched language.
_MIN_ENGLISH_WORDS = 4
# English words that are hardly ever used inside a Telugu or Hindi sentence.
_ENGLISH_ONLY = frozenset(
    "the a an is are was were am be been do does did have has had will would can could should i i'm i'd i'll you your my me "
    "we our it's that's this that these those what what's which who when where why how tell show give explain speak talk "
    "want need like know and or but if of in on to for from with about at there any some more".split()
)
_COURTESIES = re.compile(r"\b(?:thank you(?: so much| very much)?|thanks|excuse me|good (?:morning|evening|afternoon)|"
                         r"see you|you too|that's (?:it|all|right|correct|fine)|it is(?= correct| right)?)\b", re.IGNORECASE)
_DIGIT_WORDS = re.compile(r"\b(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|double|triple)\b", re.IGNORECASE)


# Telugu and Hindi (Devanagari) digits -> 0-9
_INDIC_DIGITS = str.maketrans("౦౧౨౩౪౫౬౭౮౯०१२३४५६७८९", "0123456789" * 2)


def to_english_digits(text: str) -> str:
    return text.translate(_INDIC_DIGITS)


# Speech recognition writes much Telugu and Hindi in English letters, spelled in endless ways ("Naaku Creta gurinchi
# cheptava?", "mileage entostundi"). A word list misses most of it, so the languages are told apart by the letter
# patterns of example sentences (romanised_examples.json; more examples may simply be added there).
_EXAMPLES = Path(__file__).with_name("romanised_examples.json")
_CODES = ("en", "te", "hi")
_CLEAR = 1.0  # how much better Telugu or Hindi must fit than English
_MAX_PER_WORD = 3.0  # one odd word must not outweigh the rest of the sentence


def _latin_words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower().replace("’", "'"))


def _patterns(word: str) -> list[str]:
    word = f"^{word}$"
    return [word[i:i + n] for n in (2, 3, 4) for i in range(len(word) + 1 - n)]


@lru_cache(maxsize=1)
def _pattern_fit() -> dict[str, tuple[float, ...]]:
    """How typical each letter pattern is of English, Telugu and Hindi (log probabilities)."""
    examples = json.loads(_EXAMPLES.read_text(encoding="utf-8"))
    counts = {code: Counter(p for text in examples[code] for w in _latin_words(text) for p in _patterns(w)) for code in _CODES}
    known = set().union(*counts.values())
    totals = {code: sum(c.values()) + 0.5 * len(known) for code, c in counts.items()}
    return {
        p: tuple(math.log((counts[code][p] + 0.5) / totals[code]) for code in _CODES)
        for p in known if sum(counts[code][p] for code in _CODES) >= 3
    }


def romanised_language(text: str, clear: float = _CLEAR) -> str | None:
    """"te" or "hi" when English letters clearly spell Telugu or Hindi, else None. One word alone (often a name)
    decides nothing."""
    words = _latin_words(text)
    if len(words) < 2:
        return None
    fit, total = _pattern_fit(), [0.0, 0.0, 0.0]
    for word in words:
        found = [fit[p] for p in _patterns(word) if p in fit]
        if found:
            mean = [sum(f[i] for f in found) / len(found) for i in range(3)]
            total = [t + max(m - max(mean), -_MAX_PER_WORD) for t, m in zip(total, mean)]
    english, telugu, hindi = total
    if max(telugu, hindi) - english < clear:
        return None
    return "te" if telugu >= hindi else "hi"


def script_language(text: str) -> str | None:
    """"te", "hi" or "en" by the script used most, or None when there are no such letters (digits only)."""
    counts = {code: len(pattern.findall(text)) for code, pattern in _SCRIPTS.items()}
    best = max(counts, key=lambda code: counts[code])
    return best if counts[best] else None


# Car names whose number is said in English. The Telugu and Hindi voices read "i20" as "ai iravai" / "ai bees".
_CAR_NAME = re.compile(
    r"(?<![A-Za-z0-9])(?:(?P<i>i|ఐ|आई|आइ)[\s-]?(?P<n>10|20)|(?:IONIQ|అయోనిక్|ఐయోనిక్|आयोनिक|आयनिक)[\s-]?5)(?![\d.,]*\d)",
    re.IGNORECASE,
)
_CAR_NAME_SOUNDS = {
    "te": {"10": "ఐ టెన్", "20": "ఐ ట్వంటీ", None: "అయోనిక్ ఫైవ్"},
    "hi": {"10": "आई टेन", "20": "आई ट्वेंटी", None: "आयोनिक फाइव"},
}


def spoken_car_names(text: str, language: str | None) -> str:
    """`text` as it should be given to the voice: "i20" is said "i twenty" in every language."""
    sounds = _CAR_NAME_SOUNDS.get((language or "")[:2])
    return _CAR_NAME.sub(lambda m: sounds[m.group("n")], text) if sounds else text


def is_only_english(text: str) -> bool:
    """English words and not one Telugu or Hindi letter."""
    return bool(_SCRIPTS["en"].search(text)) and not any(_SCRIPTS[code].search(text) for code in ("te", "hi"))


def is_english_aside(sentence: str, reply_language: str | None) -> bool:
    """An English statement inside a Telugu or Hindi reply: Claude's note to itself, not for the customer.

    Questions and number read-backs are kept, as are short names such as "Bharath Hyundai Motors".
    """
    return (
        reply_language in ("te", "hi")
        and is_only_english(sentence)
        and "?" not in sentence
        and len(re.findall(r"[A-Za-z']+", sentence)) >= _MIN_ENGLISH_WORDS
        and len(re.findall(r"\d", sentence)) < 5
    )


def _says_something_in_english(text: str) -> bool:
    """Not only words that people also use inside Telugu and Hindi ("Okay, thank you", "Diesel automatic price?")."""
    words = _latin_words(_COURTESIES.sub(" ", text))
    return len(words) >= 2 and any(w in _ENGLISH_ONLY for w in words)


# A language the customer asks for by name: "explain it in Hindi", "తెలుగులో చెప్పండి", "Hindi mein bataiye".
_LANGUAGE_NAMES = {
    "te": r"telugu|తెలుగు|तेलुगु|तेलुगू",
    "hi": r"hindi|హిందీ|హింది|हिंदी|हिन्दी",
    "en": r"english|ఇంగ్లిష్|ఇంగ్లీష్|ఇంగ్లీషు|ఆంగ్లం|अंग्रेज़ी|अंग्रेजी|इंग्लिश",
}
_SPEAKING = (
    r"\b(?:speak|speaking|talk|talking|tell|say|explain|repeat|answer|reply|continue|switch|change|chepp\w*|chept\w*|chepu|"
    r"matlad\w*|maatlaad\w*|bata\w*|bol\w*|baat|samjha\w*)\b|చెప్ప|చెప్తా|మాట్లాడ|వివరిం|बता|बोल|बात|समझा"
)
_ASKS_LANGUAGE = {
    code: re.compile(
        rf"\b(?:in|to|speak|talk)\s+(?:only\s+)?(?:{names})\b|(?:{names})[\s\u200c\u200d-]*(?:lo\b|loo\b|mein\b|me\b|లో|में)", re.IGNORECASE
    )
    for code, names in _LANGUAGE_NAMES.items()
}
_ONLY_A_LANGUAGE = {
    code: re.compile(rf"\W*(?:(?:no|sorry|okay|ok|only)\W+)?(?:{names})(?:\W+(?:please|only|sir|madam|plz))*\W*", re.IGNORECASE)
    for code, names in _LANGUAGE_NAMES.items()
}
# "I don't understand Hindi", "not in English", "a Telugu speaking executive", "the brochure in Hindi": no wish to switch.
_NOT_THIS_LANGUAGE = (
    r"(?:not|don'?t|can'?t|cannot|no)\s+(?:\w+\s+){{0,2}}(?:in\s+|to\s+)?(?:{names})"
    r"|(?:{names})[\s\u200c\u200d-]*(?:lo|loo|mein|me|లో|में)\s+(?:kaadu|kadu|vaddu|nahi|nahin|mat|కాదు|వద్దు|नहीं|मत)"
)
_ABOUT_SOMETHING_ELSE = re.compile(
    r"\b(?:brochure|manual|documents?|papers?|website|video|catalog(?:ue)?|executive|person|someone|staff|anyone|name)\b", re.IGNORECASE
)


def requested_language(text: str) -> str | None:
    """The language the customer asks to be answered in, or None. The last one named counts."""
    for code, only in _ONLY_A_LANGUAGE.items():
        if only.fullmatch(text):
            return code
    if not re.search(_SPEAKING, text, re.IGNORECASE) or _ABOUT_SOMETHING_ELSE.search(text):
        return None
    asked = []
    for code, pattern in _ASKS_LANGUAGE.items():
        refused = re.sub(_NOT_THIS_LANGUAGE.format(names=_LANGUAGE_NAMES[code]), " ", text, flags=re.IGNORECASE)
        asked += [(match.start(), code) for match in pattern.finditer(refused)]
    return max(asked)[1] if asked else None


def customer_language(text: str, previous: str | None) -> str | None:
    """The language to answer `text` in. Every message decides for itself; `previous` only helps when it is
    unclear: digits, names, "yes", "thank you", a car name. A language asked for by name always counts."""
    if wanted := requested_language(text):
        return wanted
    detected = script_language(text)
    if detected is None:
        return previous
    if detected != "en":
        return detected
    english = _says_something_in_english(text)
    if not english:
        for code in ("te", "hi"):
            if _SCRIPTS[code].search(text):
                return code  # "Creta automatic price ఎంత?": mostly English words, but a Telugu sentence
    if spelled := romanised_language(_DIGIT_WORDS.sub(" ", text)):
        return spelled
    return "en" if english else previous or "en"


_MARKS = {"te": "(తెలుగులో) ", "hi": "(हिन्दी में) "}


def marked_language(message: str, language: str | None) -> str:
    """`message` as Claude sees it: Telugu or Hindi in English letters is marked as such, in its own script. Without
    the mark Claude often stays in English, or copies the English letters, right after a switch."""
    if language in _MARKS and script_language(message) == "en":
        return _MARKS[language] + message
    return message


def reply_language_note(language: str, message: str = "") -> str:
    """`message`: what the customer just said. Claude copies its letters unless told not to."""
    if language in ("te", "hi") and script_language(message) == "en":
        return _REPLY_STYLE[language] + _OWN_SCRIPT[language]
    return _REPLY_STYLE[language]
