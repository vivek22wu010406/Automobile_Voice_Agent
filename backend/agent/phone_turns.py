"""Mobile number turns that need no language model: reading, counting, checking and confirming a number.

Only clear cases are decided here: the customer says just a number, or just "yes" to a number that was read
back. Anything else (a correction, a question, unclear words) returns None and is left to Claude.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal
import unicodedata

from backend.agent.language import to_english_digits

PHONE_DIGITS = 10


def _keys(words: str) -> frozenset[str]:
    return frozenset(unicodedata.normalize("NFC", w) for w in words.split())


def _numbers(**groups: str) -> dict[str, str]:
    return {w: digits.lstrip("d") for digits, words in groups.items() for w in _keys(words)}


_DIGITS = _numbers(
    d0="zero oh o సున్నా సున్న జీరో शून्य ज़ीरो जीरो",
    d1="one ఒకటి ఒకట వన్ एक वन",
    d2="two రెండు టూ टू दो",
    d3="three మూడు త్రీ तीन थ्री",
    d4="four నాలుగు ఫోర్ चार फोर फ़ोर",
    d5="five ఐదు అయిదు ఫైవ్ पांच पाँच फाइव फ़ाइव",
    d6="six ఆరు సిక్స్ छह छः छ छे सिक्स",
    d7="seven ఏడు సెవెన్ सात सेवन",
    d8="eight ఎనిమిది ఎయిట్ आठ एट",
    d9="nine తొమ్మిది నైన్ नौ नाइन",
)
_TEENS = _numbers(d10="ten", d11="eleven", d12="twelve", d13="thirteen", d14="fourteen", d15="fifteen",
                  d16="sixteen", d17="seventeen", d18="eighteen", d19="nineteen")
_TENS = _numbers(d2="twenty", d3="thirty", d4="forty fourty", d5="fifty", d6="sixty", d7="seventy", d8="eighty",
                 d9="ninety")
_REPEAT = {w: n for n, words in ((2, "double డబుల్ डबल"), (3, "triple ట్రిపుల్ ट्रिपल")) for w in _keys(words)}

_NUMBER_WORDS = _keys("number mobile phone contact నంబర్ నెంబర్ నంబరు నెంబరు మొబైల్ ఫోన్ नंबर नम्बर मोबाइल फोन फ़ोन")
# Words around a number that add nothing to it.
_FILLERS = _NUMBER_WORDS | _keys(
    "my is it it's its the a this that that's here here's so and um uh yes yeah ya ok okay sir madam please plus note "
    "నా నాది ఇది అండి సార్ మేడమ్ అవును ఓకే సరే ప్లస్ मेरा मेरी है हैं यह ये जी सर मैडम हाँ हां ओके प्लस और"
)
_NO = _keys("no nope not కాదు కాదండి వద్దు నో नहीं नही ना")
_YES = _keys(
    "yes yeah yep yup ya correct right ok okay exactly sure haan han sahi theek thik bilkul avunu avunandi sare "
    "అవును అవునండి అవునవును కరెక్ట్ కరెక్టే కరెక్టు "
    "సరే సరైనదే సరిగ్గా ఓకే ఎస్ యెస్ రైట్ हाँ हां हा सही ठीक बिल्कुल बिलकुल ओके यस करेक्ट"
)
_YES_FILLERS = _keys("it is it's its that that's this sir madam the number now hai ji andi అండి సార్ ఉంది ఇది నంబర్ है जी यह ये नंबर सर thank you thanks")

# The agent's last words asked for the number, or read it back.
_ASKED = re.compile(r"mobile|phone|number|digit|నంబర్|నెంబర్|మొబైల్|అంకె|नंबर|मोबाइल|अंक", re.IGNORECASE)

REPLIES: dict[str, dict[str, str]] = {
    "valid": {
        "en": "Let me repeat that: {number}. Is that correct?",
        "te": "మీ నంబర్ మళ్ళీ చెబుతాను: {number}. ఇది సరైనదేనా?",
        "hi": "मैं आपका नंबर दोहराती हूँ: {number}. क्या यह सही है?",
    },
    "changed": {
        "en": "Okay, I've changed it. {number}. Is that correct?",
        "te": "సరే, మార్చాను. {number}. ఇది సరైనదేనా?",
        "hi": "ठीक है, बदल दिया है. {number}. क्या यह सही है?",
    },
    "too_few": {
        "en": "I got only {count} digits. Could you please say all 10 digits?",
        "te": "నాకు {count} అంకెలు మాత్రమే వినిపించాయి. దయచేసి మొత్తం 10 అంకెలు చెప్పగలరా?",
        "hi": "मुझे सिर्फ़ {count} अंक सुनाई दिए. कृपया पूरे 10 अंक बता दीजिए?",
    },
    "too_many": {
        "en": "I got {count} digits, but a mobile number has 10. Could you please say it again?",
        "te": "నాకు {count} అంకెలు వినిపించాయి, కానీ మొబైల్ నంబర్‌లో 10 అంకెలే ఉంటాయి. దయచేసి మళ్ళీ చెప్పగలరా?",
        "hi": "मुझे {count} अंक सुनाई दिए, लेकिन मोबाइल नंबर में 10 अंक होते हैं. कृपया फिर से बता दीजिए?",
    },
    "bad_start": {
        "en": "Mobile numbers start with 6, 7, 8 or 9. Could you please say the number again?",
        "te": "మొబైల్ నంబర్ 6, 7, 8 లేదా 9 తో మొదలవుతుంది. దయచేసి నంబర్ మళ్ళీ చెప్పగలరా?",
        "hi": "मोबाइल नंबर 6, 7, 8 या 9 से शुरू होता है. कृपया नंबर फिर से बता दीजिए?",
    },
    "confirmed": {
        "en": "Thank you, {name}. How may I assist you today?",
        "te": "ధన్యవాదాలు, {name} గారు. నేను మీకు ఎలా సహాయం చేయగలను?",
        "hi": "धन्यवाद, {name} जी. मैं आपकी क्या सहायता कर सकती हूँ?",
    },
}


@dataclass(frozen=True)
class SpokenNumber:
    digits: str
    only_number: bool  # nothing but the number and filler words was said
    says_no: bool
    names_number: bool  # "my number is ..."


@dataclass(frozen=True)
class PhoneTurn:
    kind: Literal["valid", "changed", "too_few", "too_many", "bad_start", "confirmed"]
    digits: str = ""


def _tokens(text: str) -> list[str]:
    clean = unicodedata.normalize("NFC", to_english_digits(text)).lower().replace("’", "'")
    clean = re.sub(r"(?<!\d)[.](?!\d)|(?<=\d)[.](?!\d)|(?<!\d)[.](?=\d)|[,!?।+\-–()\"…]", " ", clean)
    return clean.split()


def read_number(text: str) -> SpokenNumber:
    """Digits in `text`, whether written as digits or said as words ("double three", "ninety eight")."""
    digits, only_number, says_no, names_number = "", True, False, False
    tokens = _tokens(text)
    i = 0

    def one_digit(token: str) -> str:
        return token if len(token) == 1 and token in "0123456789" else _DIGITS.get(token, "")

    while i < len(tokens):
        token = tokens[i]
        following = one_digit(tokens[i + 1]) if i + 1 < len(tokens) else ""
        if token in ("oh", "o") and not digits:
            pass  # "Oh, nine eight ...": how people start speaking, not a zero
        elif re.fullmatch(r"[0-9]+", token):
            digits += token
        elif token in _DIGITS:
            digits += _DIGITS[token]
        elif token in _REPEAT and following:
            digits += following * _REPEAT[token]
            i += 1
        elif token in _TEENS:
            digits += _TEENS[token]
        elif token in _TENS:
            if following and following != "0":
                digits += _TENS[token] + following
                i += 1
            else:
                digits += _TENS[token] + "0"
        elif token in _NO:
            says_no = True
        elif token in _FILLERS:
            names_number = names_number or token in _NUMBER_WORDS
        else:
            only_number = False
        i += 1
    return SpokenNumber(digits, only_number, says_no, names_number)


def without_prefix(digits: str) -> str:
    """Drop +91 or a leading 0, and a number that was simply said twice."""
    if len(digits) == 12 and digits.startswith("91"):
        return digits[2:]
    if len(digits) == 11 and digits.startswith("0"):
        return digits[1:]
    if len(digits) == 2 * PHONE_DIGITS and digits[:PHONE_DIGITS] == digits[PHONE_DIGITS:]:
        return digits[:PHONE_DIGITS]
    return digits


def problem_with(digits: str) -> Literal["too_few", "too_many", "bad_start"] | None:
    """Why this is not an Indian mobile number, or None when it is one."""
    if len(digits) < PHONE_DIGITS:
        return "too_few"
    if len(digits) > PHONE_DIGITS:
        return "too_many"
    return None if digits[0] in "6789" else "bad_start"


def says_only_yes(text: str) -> bool:
    tokens = _tokens(text)
    return any(t in _YES for t in tokens) and all(t in _YES or t in _YES_FILLERS for t in tokens)


# A number read back one digit at a time, as the agent does: "9 8 4 8 0, 1 2 3 4 5".
_READ_BACK = re.compile(r"(?<!\d)\d(?: \d){4}, \d(?: \d){4}(?!\d)")


def number_read_back(agent_text: str) -> str:
    """The last full number the agent read back digit by digit, or ""."""
    found = _READ_BACK.findall(to_english_digits(agent_text))
    return re.sub(r"[^0-9]", "", found[-1]) if found else ""


def was_read_back(number: str, agent_text: str) -> bool:
    return bool(number) and number in re.sub(r"[^0-9]", "", to_english_digits(agent_text))


def decide(
    message: str, *, stored: str | None, confirmed: bool, last_agent_text: str, partial: str = ""
) -> PhoneTurn | None:
    """What to do with `message`, or None to leave it to Claude.

    `stored` is the number on record, `partial` the digits of the previous message if those were too few.
    """
    if confirmed:
        return None  # a later change is a correction, which needs understanding
    said = read_number(message)
    if not said.digits:
        # "Yes" counts only for the number that was really read back in full just before.
        if says_only_yes(message):
            if stored and was_read_back(stored, last_agent_text):
                return PhoneTurn("confirmed", stored)
            # The agent read back a number it did not save: the customer confirms what they heard.
            heard = number_read_back(last_agent_text)
            if heard and problem_with(heard) is None:
                return PhoneTurn("confirmed", heard)
        return None
    if not said.only_number:
        return None
    number = without_prefix(said.digits)
    if problem_with(number) == "too_few" and partial and problem_with(without_prefix(partial + number)) is None:
        number = without_prefix(partial + number)  # the rest of a number given in two parts
    problem = problem_with(number)
    if problem is None:
        return PhoneTurn("changed" if stored and stored != number else "valid", number)
    if said.says_no or (stored and len(number) < 7):
        return None  # "no, five": which digit is meant needs understanding
    if not _ASKED.search(last_agent_text) and len(number) < 7:
        return None  # some other number: a year, a count, a budget
    return PhoneTurn(problem, number)


def is_unfinished(message: str, last_agent_text: str) -> bool:
    """The customer is in the middle of their number ("nine eight four ...", "my number is ...")."""
    said = read_number(message)
    if not said.only_number or said.says_no or not _ASKED.search(last_agent_text):
        return False
    return (0 < len(without_prefix(said.digits)) < PHONE_DIGITS) or (not said.digits and said.names_number)


def reply(turn: PhoneTurn, language: str | None, *, spoken_number: str = "", name: str = "") -> str:
    texts = REPLIES[turn.kind]
    return texts.get(language or "en", texts["en"]).format(number=spoken_number, count=len(turn.digits), name=name)
