"""Test-drive dates: what "tomorrow" means today, and one way to write a date down."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import re
import unicodedata

INDIA = timezone(timedelta(hours=5, minutes=30))

_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")
# Used only if Claude passes the customer's word instead of the date. (Hindi "कल" is also "yesterday", which
# nobody books.)
_RELATIVE = {
    unicodedata.normalize("NFC", word): days
    for days, words in (
        (0, ("today", "ఈరోజు", "ఈ రోజు", "ఇవాళ", "आज")),
        (1, ("tomorrow", "రేపు", "कल")),
        (2, ("day after tomorrow", "the day after tomorrow", "ఎల్లుండి", "परसों")),
    )
    for word in words
}


def india_today() -> date:
    return datetime.now(INDIA).date()


def written_date(day: date) -> str:
    """22 December 2026"""
    return f"{day.day} {_MONTHS[day.month - 1]} {day.year}"


def calendar_note(today: date) -> dict[str, str]:
    """Today and the next seven days, so that Claude looks a day up instead of calculating it.

    Written the way people say it: Claude repeats what it sees here ("2026-12-22") to the customer.
    """
    days = [today + timedelta(days=n) for n in range(8)]
    names = [f"{d:%A} {d.day} {_MONTHS[d.month - 1]}" for d in days]
    return {"today": names[0], "tomorrow": names[1], "following_days": ", ".join(names[2:])}


def resolve_date(text: str, today: date) -> date | None:
    """The day meant by "2026-12-22", "22 December" or "tomorrow"; None for anything vaguer."""
    clean = unicodedata.normalize("NFC", text).strip().strip(".").lower()
    clean = re.sub(r"^(?:mon|tues|wednes|thurs|fri|satur|sun)day,? (?=\d)", "", clean)  # "Tuesday 22 December"
    if clean in _RELATIVE:
        return today + timedelta(days=_RELATIVE[clean])
    if match := re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", clean):
        year, month, day = (int(g) for g in match.groups())
    elif match := re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)? ([a-z]+),?(?: (\d{4}))?", clean):
        months = [m.lower() for m in _MONTHS]
        month = next((i + 1 for i, m in enumerate(months) if match[2] in (m, m[:3])), 0)
        day, year = int(match[1]), int(match[3] or today.year)
        if month and not match[3] and (month, day) < (today.month, today.day):
            year += 1  # "5 January", said in December
    else:
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


# ---------------- The reply after a recorded request, spoken without a second Claude call ----------------

_MONTHS_TE = ("జనవరి", "ఫిబ్రవరి", "మార్చి", "ఏప్రిల్", "మే", "జూన్", "జూలై", "ఆగస్టు", "సెప్టెంబర్", "అక్టోబర్", "నవంబర్",
              "డిసెంబర్")
_MONTHS_HI = ("जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर")
_DAY_PARTS = {  # up to this hour
    "te": ((4, "రాత్రి"), (12, "ఉదయం"), (16, "మధ్యాహ్నం"), (19, "సాయంత్రం"), (24, "రాత్రి")),
    "hi": ((4, "रात"), (12, "सुबह"), (16, "दोपहर"), (19, "शाम"), (24, "रात")),
}
_REPLIES = {
    "en": "Thank you, {name}. I have noted your test drive request for the {car} on {when}. Our sales executive will "
          "call you shortly on the number you gave. Is there anything else I can help you with?",
    "te": "ధన్యవాదాలు, {name} గారు. {when} {car} టెస్ట్ డ్రైవ్ కోసం మీ రిక్వెస్ట్ నమోదు చేశాను. మా సేల్స్ ఎగ్జిక్యూటివ్ "
          "మీరు ఇచ్చిన నంబర్‌కు త్వరలో కాల్ చేస్తారు. ఇంకా ఏమైనా సహాయం కావాలా?",
    "hi": "धन्यवाद, {name} जी. {when} {car} की टेस्ट ड्राइव के लिए आपका अनुरोध दर्ज कर लिया है. हमारे सेल्स एग्जीक्यूटिव "
          "आपके दिए गए नंबर पर जल्द ही कॉल करेंगे. क्या मैं आपकी और कोई मदद कर सकती हूँ?",
}
_CHANGED_REPLIES = {
    "en": "Sure, {name}. I have changed your test drive request to the {car} on {when}. Our sales executive will call "
          "you shortly on the number you gave. Is there anything else I can help you with?",
    "te": "సరే, {name} గారు. మీ టెస్ట్ డ్రైవ్ రిక్వెస్ట్‌ను {when} {car} కోసం మార్చాను. మా సేల్స్ ఎగ్జిక్యూటివ్ మీరు ఇచ్చిన "
          "నంబర్‌కు త్వరలో కాల్ చేస్తారు. ఇంకా ఏమైనా సహాయం కావాలా?",
    "hi": "ठीक है, {name} जी. आपकी टेस्ट ड्राइव का अनुरोध बदलकर {when} {car} के लिए कर दिया है. हमारे सेल्स एग्जीक्यूटिव "
          "आपके दिए गए नंबर पर जल्द ही कॉल करेंगे. क्या मैं आपकी और कोई मदद कर सकती हूँ?",
}
_CLOCK = re.compile(r"(\d{1,2})(?::(\d{2}))?\s*([ap])\.?\s?m\.?", re.IGNORECASE)


def _spoken_when(day: date, clock: str, language: str) -> str | None:
    match = _CLOCK.fullmatch(clock.strip())
    if match is None or not 1 <= int(match[1]) <= 12 or int(match[2] or 0) > 59:
        return None
    hour, minutes = int(match[1]), match[2] or "00"
    time = str(hour) if minutes == "00" else f"{hour}:{minutes}"
    if language == "en":
        return f"{day.day} {_MONTHS[day.month - 1]} at {time} {match[3].upper()}M"
    hour_24 = hour % 12 + (12 if match[3].lower() == "p" else 0)
    part = next(name for until, name in _DAY_PARTS[language] if hour_24 < until)
    if language == "te":
        return f"{_MONTHS_TE[day.month - 1]} {day.day}, {part} {time} గంటలకు"
    return f"{day.day} {_MONTHS_HI[day.month - 1]}, {part} {time} बजे"


def recorded_reply(
    language: str | None, name: str, model: str, preferred_date: str, preferred_time: str, changed: bool = False
) -> str | None:
    """What to tell the customer about the request just recorded; None (Claude replies) unless all of it is clear."""
    language = language or "en"
    day = resolve_date(preferred_date, india_today())
    if language not in _REPLIES or not name or not model or day is None:
        return None
    when = _spoken_when(day, preferred_time, language)
    if when is None:
        return None
    return (_CHANGED_REPLIES if changed else _REPLIES)[language].format(name=name, car=model.removeprefix("Hyundai ").strip(), when=when)
