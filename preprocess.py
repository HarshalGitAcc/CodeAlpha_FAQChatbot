"""NLP text preprocessing pipeline for QueryBridge."""

from __future__ import annotations

import difflib
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Set, Tuple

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

# Preserve negation and key intent/question words so intent differences are retained.
PRESERVED_WORDS: Set[str] = {
    "no",
    "not",
    "nor",
    "neither",
    "never",
    "cannot",
    "without",
    "when",
    "where",
    "which",
    "how",
    "against",
    "between",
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

# Phrase/technical-term normalization BEFORE punctuation stripping so B.Tech, B.E., AI/ML stay intact.
_PHRASE_PATTERNS = (
    (re.compile(r"\bb\.?\s*tech\b"), " btech bachelor technology "),
    (re.compile(r"\bm\.?\s*tech\b"), " mtech master technology "),
    (re.compile(r"\bb\.?\s*e\b\.?"), " bachelor engineering "),
    (re.compile(r"\bai\s*/\s*ml\b"), " artificial intelligence machine learning "),
    (re.compile(r"\baiml\b"), " artificial intelligence machine learning "),
    (re.compile(r"\b10\s*\+\s*2\b"), " 12th higher secondary "),
    (re.compile(r"\bwi-?fi\b"), " wifi "),
    (re.compile(r"\banti-?ragging\b"), " anti ragging "),
    (re.compile(r"\bon-?campus\b"), " on campus "),
    (re.compile(r"\boff-?campus\b"), " off campus "),
    (re.compile(r"\bin-?hand\b"), " in hand "),
)

# Unambiguous abbreviation expansions.
_UNAMBIGUOUS_ABBREVS = {
    "clg": "college",
    "clgs": "college",
    "govt": "government",
    "pvt": "private",
    "uni": "university",
    "univ": "university",
    "cse": "computer science engineering",
    "ece": "electronics communication engineering",
    "ai": "artificial intelligence",
    "ml": "machine learning",
    "ug": "undergraduate",
    "jee": "joint entrance examination jee",
    "gujcet": "gujarat common entrance test gujcet",
    "iit": "indian institute technology iit",
    "iits": "indian institute technology iit",
    "nit": "national institute technology nit",
    "nits": "national institute technology nit",
    "iiit": "indian institute information technology iiit",
    "iiits": "indian institute information technology iiit",
    "tfw": "tuition fee waiver tfw",
    "noc": "no objection certificate noc",
    "ppo": "pre placement offer ppo",
    "atkt": "allowed keep term backlog atkt",
    "d2d": "diploma degree lateral entry d2d",
    "cbcs": "choice based credit system cbcs",
    "cgpa": "cgpa",
    "sgpa": "sgpa",
}

# Domain-specific spelling corrections (applied internally for matching only).
_SPELLING_CORRECTIONS = {
    "collage": "college",
    "coleg": "college",
    "colage": "college",
    "colleage": "college",
    "admision": "admission",
    "admisson": "admission",
    "addmission": "admission",
    "admisssion": "admission",
    "scholership": "scholarship",
    "scolarship": "scholarship",
    "scholarshp": "scholarship",
    "placment": "placement",
    "placemnt": "placement",
    "placments": "placements",
    "enginering": "engineering",
    "engeneering": "engineering",
    "enginearing": "engineering",
    "enginnering": "engineering",
    "intenship": "internship",
    "intership": "internship",
    "internshp": "internship",
    "eligiblity": "eligibility",
    "eligibilty": "eligibility",
    "elgibility": "eligibility",
    "hostal": "hostel",
    "hostle": "hostel",
    "univercity": "university",
    "univeristy": "university",
    "cources": "courses",
    "cource": "course",
    "tution": "tuition",
    "sylabus": "syllabus",
    "examinaton": "examination",
    "documnet": "document",
    "documnets": "documents",
    "certficate": "certificate",
    "libary": "library",
    "facilties": "facilities",
    "faciities": "facilities",
    "availble": "available",
    "availabel": "available",
    "requried": "required",
    "mangement": "management",
    "compuetr": "computer",
    "technolgy": "technology",
    "feeses": "fees",
    "bonafied": "bonafide",
    "revalution": "revaluation",
    "recruter": "recruiter",
    "aply": "apply",
    "semister": "semester",
}

# Protected terms that must never be altered by fuzzy spelling correction.
_PROTECTED_TERMS: Set[str] = {
    "btech",
    "mtech",
    "gujcet",
    "josaa",
    "acpc",
    "aicte",
    "naac",
    "nptel",
    "swayam",
    "atkt",
    "cgpa",
    "sgpa",
    "upsc",
    "gate",
    "ielts",
    "toefl",
    "gmat",
    "wifi",
    "upi",
    "emi",
    "ctc",
    "ppo",
    "noc",
    "tfw",
    "mysy",
    "nios",
    "cbcs",
    "vlsi",
    "cad",
    "cam",
    "iot",
    "cse",
    "ece",
    "iit",
    "nit",
    "iiit",
    "jee",
    "nirf",
    "ugc",
    "nba",
    "nss",
    "ncc",
    "erp",
    "mba",
    "mca",
    "bca",
    "bba",
    "bsc",
    "msc",
    "phd",
}

# Curated domain vocabulary for conservative fuzzy spelling correction.
_DOMAIN_FUZZY_VOCAB: tuple[str, ...] = (
    "admission",
    "admissions",
    "accommodation",
    "accreditation",
    "application",
    "apply",
    "attendance",
    "autonomous",
    "available",
    "bachelor",
    "backlog",
    "bonafide",
    "branch",
    "campus",
    "certificate",
    "college",
    "colleges",
    "computer",
    "counseling",
    "course",
    "courses",
    "curriculum",
    "degree",
    "department",
    "diploma",
    "document",
    "documents",
    "education",
    "eligibility",
    "engineering",
    "entrance",
    "examination",
    "examinations",
    "facilities",
    "faculty",
    "government",
    "graduation",
    "handbook",
    "hostel",
    "information",
    "internship",
    "internships",
    "library",
    "management",
    "mechanical",
    "migration",
    "placement",
    "placements",
    "postgraduate",
    "private",
    "program",
    "programs",
    "ragging",
    "recommendation",
    "refund",
    "registration",
    "scholarship",
    "scholarships",
    "semester",
    "specializations",
    "student",
    "support",
    "syllabus",
    "technology",
    "timetable",
    "transcript",
    "tuition",
    "undergraduate",
    "university",
    "verification",
)

_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")

_EDU_CONTEXT_WORDS: Set[str] = {
    "branch",
    "course",
    "courses",
    "engineering",
    "college",
    "colleges",
    "btech",
    "degree",
    "admission",
    "admissions",
    "fees",
    "eligibility",
    "placement",
    "placements",
    "department",
    "sector",
    "field",
    "helpdesk",
    "support",
    "computer",
    "cse",
    "ce",
    "it",
    "vs",
    "compare",
}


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

_STOP_WORDS: Set[str] = set(stopwords.words("english")) - PRESERVED_WORDS
_LEMMATIZER = WordNetLemmatizer()


def _expand_contractions(text: str) -> str:
    """Expand common English contractions before punctuation removal."""
    for pattern, replacement in _CONTRACTION_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def _normalize_phrases(text: str) -> str:
    """Normalize dotted/slashed technical terms before punctuation stripping."""
    for pattern, replacement in _PHRASE_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def _correct_spelling(token: str, token_set: Set[str]) -> str:
    """Apply conservative domain-specific spelling correction to a single token."""
    if token in _PROTECTED_TERMS:
        return token

    if token == "collage" and token_set.intersection({"photo", "picture", "art", "image"}):
        return token

    if token in _SPELLING_CORRECTIONS:
        return _SPELLING_CORRECTIONS[token]

    # Only fuzzy-correct longer unknown tokens that are not already in WordNet or stopwords.
    if len(token) >= 5 and token not in _STOP_WORDS and token not in _DOMAIN_FUZZY_VOCAB:
        matches = difflib.get_close_matches(token, _DOMAIN_FUZZY_VOCAB, n=1, cutoff=0.84)
        if matches:
            return matches[0]

    return token


def _expand_token_contextually(
    token: str, prev_tok: Optional[str], next_tok: Optional[str], token_set: Set[str]
) -> List[str]:
    """Expand domain abbreviations and context-sensitive terms safely."""
    if token in _UNAMBIGUOUS_ABBREVS:
        return _UNAMBIGUOUS_ABBREVS[token].split()

    # Context-sensitive 'be': only expand if clearly referring to Bachelor of Engineering.
    if token == "be":
        if (prev_tok in _EDU_CONTEXT_WORDS or next_tok in _EDU_CONTEXT_WORDS) and prev_tok not in {
            "will",
            "can",
            "should",
            "would",
            "may",
            "might",
            "must",
            "to",
        }:
            return ["bachelor", "engineering"]
        return [token]

    # Context-sensitive 'ce': Computer Engineering.
    if token == "ce":
        if prev_tok in _EDU_CONTEXT_WORDS or next_tok in _EDU_CONTEXT_WORDS or token_set.intersection(
            {"cse", "branch", "engineering", "btech", "college"}
        ):
            return ["computer", "engineering"]
        return [token]

    # Context-sensitive 'it': Information Technology (avoid pronoun 'it').
    if token == "it":
        if prev_tok in _EDU_CONTEXT_WORDS or next_tok in _EDU_CONTEXT_WORDS:
            return ["information", "technology"]
        return [token]

    # Context-sensitive 'pg': Postgraduate vs Paying Guest accommodation.
    if token == "pg":
        if token_set.intersection({"hostel", "room", "rent", "stay", "outside", "mess"}):
            return ["pg", "accommodation"]
        return ["postgraduate"]

    # Context-sensitive 'papers': academic documents vs old question papers.
    if token in {"paper", "papers"}:
        if token_set.intersection({"admission", "verification", "scholarship", "loan", "bring"}):
            return ["document"]
        return [token]

    if token in {"fresher", "freshers"}:
        return ["first", "year"]

    if token == "xerox":
        return ["photocopy"]

    return [token]


@lru_cache(maxsize=4096)
def _lemmatize_word(token: str) -> str:
    """Cache WordNet noun/verb lemmatization across corpus indexing and queries."""
    lemma = _LEMMATIZER.lemmatize(token, pos="n")
    return _LEMMATIZER.lemmatize(lemma, pos="v")


@lru_cache(maxsize=2048)
def _preprocess_tokens_cached(text: str) -> Tuple[str, ...]:
    """Cached internal preprocessing returning an immutable tuple of tokens."""
    normalized = unicodedata.normalize("NFKC", text).lower().strip()
    if not normalized:
        return ()

    normalized = _expand_contractions(normalized)
    normalized = _normalize_phrases(normalized)

    cleaned = _NON_ALNUM_PATTERN.sub(" ", normalized)
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    if not cleaned:
        return ()

    raw_tokens = word_tokenize(cleaned)
    raw_token_set = set(raw_tokens)

    # First pass: spelling correction and contextual abbreviation expansion.
    corrected_tokens = [_correct_spelling(tok, raw_token_set) for tok in raw_tokens]
    corrected_set = set(corrected_tokens)

    expanded_tokens: List[str] = []
    for idx, tok in enumerate(corrected_tokens):
        prev_tok = corrected_tokens[idx - 1] if idx > 0 else None
        next_tok = corrected_tokens[idx + 1] if idx + 1 < len(corrected_tokens) else None
        expanded_tokens.extend(
            _expand_token_contextually(tok, prev_tok, next_tok, corrected_set)
        )

    # Second pass: stop-word filtering and cached lemmatization.
    processed: List[str] = []
    for token in expanded_tokens:
        if not token or token in _STOP_WORDS:
            continue
        if not any(ch.isalnum() for ch in token):
            continue
        lemma = _lemmatize_word(token)
        if lemma and lemma not in _STOP_WORDS:
            processed.append(lemma)

    return tuple(processed)


def preprocess_tokens(text: object) -> List[str]:
    """Normalize, spell-correct, expand abbreviations, tokenize, filter, and lemmatize."""
    if not isinstance(text, str):
        return []
    return list(_preprocess_tokens_cached(text))


def preprocess_text(text: object) -> str:
    """Preprocess input text and return a space-joined normalized string."""
    if not isinstance(text, str):
        return ""
    return " ".join(_preprocess_tokens_cached(text))
