"""NLP text preprocessing pipeline for QueryBridge."""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path
from typing import List, Set

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Ensure project-local nltk_data directory is discoverable in both local and deployed environments.
_PROJECT_ROOT = Path(__file__).resolve().parent
_LOCAL_NLTK_DATA = _PROJECT_ROOT / "nltk_data"
if _LOCAL_NLTK_DATA.is_dir():
    local_path_str = str(_LOCAL_NLTK_DATA)
    if local_path_str not in nltk.data.path:
        nltk.data.path.insert(0, local_path_str)

_ENV_NLTK_DATA = os.environ.get("NLTK_DATA")
if _ENV_NLTK_DATA and _ENV_NLTK_DATA not in nltk.data.path:
    nltk.data.path.insert(0, _ENV_NLTK_DATA)

REQUIRED_NLTK_RESOURCES = (
    ("punkt", "tokenizers/punkt"),
    ("punkt_tab", "tokenizers/punkt_tab"),
    ("stopwords", "corpora/stopwords"),
    ("wordnet", "corpora/wordnet"),
    ("omw-1.4", "corpora/omw-1.4"),
)

# Preserve negation words so queries like "not available" or "no entrance exam" retain intent.
PRESERVED_NEGATIONS: Set[str] = {
    "no",
    "not",
    "nor",
    "neither",
    "never",
    "cannot",
    "without",
}

_CONTRACTION_PATTERNS = (
    (re.compile(r"\bcan't\b"), "cannot"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bshan't\b"), "shall not"),
    (re.compile(r"\bain't\b"), "is not"),
    (re.compile(r"n't\b"), " not"),
    (re.compile(r"'re\b"), " are"),
    (re.compile(r"'ve\b"), " have"),
    (re.compile(r"'ll\b"), " will"),
    (re.compile(r"'m\b"), " am"),
    (re.compile(r"'d\b"), " would"),
)

_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def verify_nltk_resources() -> None:
    """Verify all required NLTK data packages are available locally."""
    missing = []
    for name, resource_path in REQUIRED_NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.data.find(f"{resource_path}.zip")
            except LookupError:
                missing.append(name)

    if missing:
        missing_str = ", ".join(missing)
        raise RuntimeError(
            f"Missing required NLTK resources: {missing_str}. "
            "Run: python -m nltk.downloader -d ./nltk_data "
            "punkt punkt_tab stopwords wordnet omw-1.4"
        )


verify_nltk_resources()

_STOP_WORDS: Set[str] = set(stopwords.words("english")) - PRESERVED_NEGATIONS
_LEMMATIZER = WordNetLemmatizer()


def _expand_contractions(text: str) -> str:
    """Expand common English contractions before punctuation removal."""
    for pattern, replacement in _CONTRACTION_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def preprocess_tokens(text: object) -> List[str]:
    """Normalize, tokenize, filter stopwords, and lemmatize input text into tokens."""
    if not isinstance(text, str):
        return []

    normalized = unicodedata.normalize("NFKC", text).lower().strip()
    if not normalized:
        return []

    normalized = _expand_contractions(normalized)
    # Replace punctuation/symbols with spaces so hyphenated or slashed terms stay separated.
    cleaned = _NON_ALNUM_PATTERN.sub(" ", normalized)
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    if not cleaned:
        return []

    raw_tokens = word_tokenize(cleaned)
    processed: List[str] = []
    for token in raw_tokens:
        if not token or token in _STOP_WORDS:
            continue
        if not any(ch.isalnum() for ch in token):
            continue
        lemma = _LEMMATIZER.lemmatize(token, pos="n")
        lemma = _LEMMATIZER.lemmatize(lemma, pos="v")
        if lemma and lemma not in _STOP_WORDS:
            processed.append(lemma)

    return processed


def preprocess_text(text: object) -> str:
    """Preprocess input text and return a space-joined normalized string."""
    return " ".join(preprocess_tokens(text))
