"""Is what speech recognition heard only the agent's own voice coming back through the microphone?

The browser removes the agent's voice from the microphone, but not always all of it. Recognition may write it in
another script than the reply ("naku" for "నాకు"), so only the consonants are compared.
"""

from __future__ import annotations

from backend.agent.language import script_language, to_english_digits

# Consonants in Unicode order; Telugu (U+0C15...) and Devanagari (U+0915...) share this order. Sounds that are
# written differently in English letters are taken as one (k/g, t/d, p/b, ch/j/s), glides (y, v, h) are left out.
_INDIC = dict(enumerate("k k k k n s s s s n t t t t n t t t t n n p p p p m - r r l l l - s s s".split(), start=0x15))
_LATIN = (("ch", "s"), ("sh", "s"), ("x", "ks"), ("ce", "se"), ("ci", "si"), ("ph", "p"))
_LATIN_SOUND = dict(zip("bcdfgjklmnpqrstz", "pktpksklmnpkrsts", strict=True))
_MIN_CONSONANTS = 6
_SAME = 0.75


def _consonants(word: str) -> str:
    word = word.lower()
    for written, sound in _LATIN:
        word = word.replace(written, sound)
    out = ""
    for ch in word:
        code = ord(ch)
        if 0x0900 <= code <= 0x097F or 0x0C00 <= code <= 0x0C7F:
            ch = "n" if code & 0x7F == 0x02 else _INDIC.get(code & 0x7F, "").strip("-")
        elif not ch.isdigit():
            ch = _LATIN_SOUND.get(ch, "")
        if ch and not out.endswith(ch):
            out += ch
    return out


def is_echo(heard: str, reply: str) -> bool:
    """True when `heard` is a piece of `reply`, the agent's current answer."""
    if script_language(heard) == script_language(reply):
        said, own = ([w.strip(".,!?;:\"'()।").lower() for w in t.split()] for t in (heard, reply))
        if sum(w in own for w in said) < _SAME * len(said):
            return False  # words the agent did not say
    spoken = [c for w in to_english_digits(reply).split() if (c := _consonants(w))]
    words = [c for w in to_english_digits(heard).split() if (c := _consonants(w))]
    if not words or not spoken:
        return False
    piece = "".join(words)
    if len(piece) < _MIN_CONSONANTS:
        return all(w in spoken for w in words)
    whole = "".join(spoken)
    parts = [piece[i:i + 3] for i in range(len(piece) - 2)]
    return sum(p in whole for p in parts) >= _SAME * len(parts)
