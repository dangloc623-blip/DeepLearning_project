"""Text cleaning and Vietnamese word segmentation utilities."""

from __future__ import annotations

import re
import unicodedata

from underthesea import word_tokenize

_URL_PATTERN: re.Pattern[str] = re.compile(
    r"(?:https?://\S+|www\.\S+)",
    flags=re.IGNORECASE,
)
_MENTION_PATTERN: re.Pattern[str] = re.compile(r"(?<!\w)@[A-Za-z0-9_.]+")
_REPEAT_LETTER_PATTERN: re.Pattern[str] = re.compile(r"([^\W\d_])\1{2,}")
_WHITESPACE_PATTERN: re.Pattern[str] = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize Vietnamese social-media text while preserving sentiment cues.

    Operations applied in order:
    1. Unicode NFC normalization.
    2. Replace all URLs with ``http``.
    3. Replace user mentions with ``@user``.
    4. Collapse letters repeated 3+ times to a single character.
    5. Collapse redundant whitespace.

    Emojis, letter casing, and expressive punctuation (``!``, ``?``, ...)
    are intentionally preserved.

    Args:
        text: Raw input text.

    Returns:
        Cleaned text string.
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    normalized = unicodedata.normalize("NFC", text)
    normalized = _URL_PATTERN.sub("http", normalized)
    normalized = _MENTION_PATTERN.sub("@user", normalized)
    normalized = _REPEAT_LETTER_PATTERN.sub(r"\1", normalized)
    normalized = _WHITESPACE_PATTERN.sub(" ", normalized).strip()
    return normalized


def segment_text(text: str) -> str:
    """Segment Vietnamese text into underscore-joined words for PhoBERT.

    Args:
        text: Cleaned input text.

    Returns:
        Word-segmented text where multi-syllable words are joined by ``_``.
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    stripped = text.strip()
    if not stripped:
        return ""

    segmented: str = word_tokenize(stripped, format="text")
    return _WHITESPACE_PATTERN.sub(" ", segmented).strip()
