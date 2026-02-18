from __future__ import annotations

import re
import unicodedata

_PUNCT_RE = re.compile(r"[^\w\s']", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_transcript(
    text: str,
    unicode_nfkc: bool = True,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> str:
    value = text.strip()
    if unicode_nfkc:
        value = unicodedata.normalize("NFKC", value)
    if lowercase:
        value = value.lower()
    if strip_punctuation:
        value = _PUNCT_RE.sub(" ", value)
    value = _SPACE_RE.sub(" ", value).strip()
    return value
