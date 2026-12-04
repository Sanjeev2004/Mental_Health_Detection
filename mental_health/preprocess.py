"""Text cleaning used before tokenization in the training notebook.

The uncased DistilBERT tokenizer lowercases later. This function keeps case
and punctuation. It only strips URLs, @mentions, hashtags, and extra spaces.
"""

from __future__ import annotations

import re

_URL = re.compile(r"http\S+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#[A-Za-z0-9_]+")
_SPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = "" if text is None else str(text)
    text = _URL.sub("", text)
    text = _MENTION.sub("", text)
    text = _HASHTAG.sub("", text)
    text = _SPACE.sub(" ", text)
    return text.strip()
