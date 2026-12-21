"""Utilities for safe execution logging without exposing API keys or customer PII."""

import re
from typing import Any

_PHONE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9\-])(?:\+?\d{1,3}[\s\-]?)?(?:\d{3,5}[\s\-]?){2,3}\d{3,5}(?![A-Za-z0-9\-])"
)
_EMAIL_PATTERN = re.compile(r"([A-Za-z0-9._%+\-]+)(@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})")
_SECRET_PATTERN = re.compile(r"(sk-ant-[A-Za-z0-9\-_]+|Bearer\s+[A-Za-z0-9\-_.]+)")
# A number said digit by digit: "9 8 4 8 0, 1 2 3 4 5" or in words, in English, Telugu or Hindi.
_SPACED_DIGITS = re.compile(r"(?<![\d.])\d(?:[\s,]+\d){5,}(?![\d.])")
_DIGIT_WORD = (
    r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|double|triple|సున్నా|ఒకటి|రెండు|మూడు|నాలుగు|ఐదు|అయిదు|ఆరు|ఏడు|"
    r"ఎనిమిది|తొమ్మిది|शून्य|जीरो|ज़ीरो|एक|दो|तीन|चार|पांच|पाँच|छह|छः|सात|आठ|नौ)"
)
_NUMBER_IN_WORDS = re.compile(rf"(?<!\w){_DIGIT_WORD}(?:[\s,.]+{_DIGIT_WORD}){{5,}}(?!\w)", re.IGNORECASE)
_ISO_DATE_PREFIX = re.compile(r"^\d{4}-\d{2}-\d{2}")

_SENSITIVE_KEYS = {
    "api_key",
    "anthropic_api_key",
    "sarvam_api_key",
    "cartesia_api_key",
    "customer_phone",
    "customer_phone_spoken",
    "phone",
    "email",
    "token",
    "authorization",
}
_NAME_KEYS = {"customer_name"}
_SAFE_ID_KEYS = {
    "session_id",
    "booking_id",
    "model_id",
    "slot_id",
    "created_at",
    "updated_at",
    "ended_at",
}


def mask_sensitive_text(text: str, max_length: int = 240) -> str:
    """Redact phone numbers, emails, and API key patterns from text before logging."""
    masked = _SECRET_PATTERN.sub("[REDACTED_SECRET]", text)
    masked = _EMAIL_PATTERN.sub(r"***\2", masked)

    def _mask_phone(match: re.Match[str]) -> str:
        raw = match.group(0)
        if _ISO_DATE_PREFIX.match(raw):
            return raw
        digits = re.sub(r"\D", "", raw)
        if 9 <= len(digits) <= 15:
            return f"***{digits[-4:]}"
        return raw

    masked = _SPACED_DIGITS.sub(lambda m: _mask_phone(m) if len(re.sub(r"\D", "", m[0])) >= 9 else "***", masked)
    masked = _NUMBER_IN_WORDS.sub("[NUMBER IN WORDS]", masked)
    masked = _PHONE_PATTERN.sub(_mask_phone, masked)
    masked = " ".join(masked.split())
    if len(masked) > max_length:
        return masked[: max_length - 3] + "..."
    return masked


def sanitize_for_log(value: Any) -> Any:
    """Recursively redact sensitive fields in dicts/lists for safe structured logging."""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            lower_key = key.lower()
            if lower_key in _SENSITIVE_KEYS:
                if (
                    isinstance(item, str)
                    and len(item) >= 4
                    and "key" not in lower_key
                    and "token" not in lower_key
                ):
                    sanitized[key] = f"***{item[-4:]}"
                else:
                    sanitized[key] = "[REDACTED]"
            elif lower_key in _NAME_KEYS:
                sanitized[key] = f"{item[0]}***" if isinstance(item, str) and item else item
            elif lower_key in _SAFE_ID_KEYS:
                sanitized[key] = item
            else:
                sanitized[key] = sanitize_for_log(item)
        return sanitized
    if isinstance(value, list):
        return [sanitize_for_log(item) for item in value]
    if isinstance(value, str):
        return mask_sensitive_text(value, max_length=160)
    return value
