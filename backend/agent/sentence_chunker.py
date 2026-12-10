"""Incremental sentence splitter for streaming LLM text into TTS-sized chunks."""

import re

_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "rs", "no", "approx", "vs", "st", "sr", "jr", "e.g", "i.e"}
_CLOSERS = "\"')]”’"
_TERMINATORS = ".!?"
_MIN_SENTENCE_CHARS = 20


def clean_for_speech(text: str) -> str:
    """Strip markdown artifacts that TTS would read aloud."""
    cleaned = text.replace("**", "").replace("__", "").replace("`", "")
    cleaned = re.sub(r"^\s*(?:[-*•]|#+|\d+[.)])\s+", "", cleaned)
    return " ".join(cleaned.split())


class SentenceChunker:
    """Accumulates streamed text and emits complete sentences as soon as they end.

    Sentence ends are `.`, `!`, `?` (optionally followed by a closing quote/bracket) followed by
    whitespace, or a newline. Decimals such as "18.73 lakh" and common abbreviations do not split.
    """

    def __init__(self, min_chars: int = _MIN_SENTENCE_CHARS) -> None:
        self._buffer = ""
        self._min_chars = max(1, min_chars)

    def feed(self, text: str) -> list[str]:
        self._buffer += text
        sentences: list[str] = []
        while True:
            end = self._find_boundary(self._buffer, self._min_chars)
            if end is None:
                break
            sentence = clean_for_speech(self._buffer[:end])
            self._buffer = self._buffer[end:]
            if sentence:
                sentences.append(sentence)
        return sentences

    def flush(self) -> str | None:
        rest = clean_for_speech(self._buffer)
        self._buffer = ""
        return rest or None

    @staticmethod
    def _find_boundary(buf: str, min_chars: int = _MIN_SENTENCE_CHARS) -> int | None:
        n = len(buf)
        for i, ch in enumerate(buf):
            if ch == "\n":
                if len(buf[:i].strip()) >= min_chars:
                    return i + 1
                continue
            if ch not in _TERMINATORS:
                continue

            j = i + 1
            while j < n and buf[j] in _CLOSERS:
                j += 1
            if j >= n:
                return None  # need the next character to decide
            nxt = buf[j]
            if nxt in _TERMINATORS:
                continue  # "..." or "?!" - boundary comes at the last terminator
            if not nxt.isspace():
                continue  # "18.73", "SX(O).Next" etc.
            if ch == ".":
                prev_word = re.findall(r"[A-Za-z.]+$", buf[:i])
                if prev_word and prev_word[0].lower().rstrip(".") in _ABBREVIATIONS:
                    continue
            if len(clean_for_speech(buf[:j])) < min_chars:
                continue  # merge short openers like "Great news!" with the first real sentence
            return j
        return None
