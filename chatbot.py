"""Hybrid TF-IDF, cosine similarity, and intent-aware FAQ matching engine for QueryBridge."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocess import preprocess_text, preprocess_tokens

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "data" / "faqs.csv"
DEFAULT_SIMILARITY_THRESHOLD = 0.41
FALLBACK_RESPONSE = (
    "I'm sorry, I couldn't find a reliable answer to that question. "
    "I can help you with college recommendations, admissions, engineering courses, "
    "eligibility, fees, scholarships, placements, internships, hostel, and campus "
    "facilities. Please try rephrasing your question."
)
AMBIGUOUS_COLLEGE_RESPONSE = (
    "Are you looking for the best engineering college, management college, or "
    "another type of college? Please mention your preferred course or branch "
    "(for example, B.Tech or CSE) so I can give a more relevant answer."
)

REQUIRED_COLUMNS = ("faq_id", "category", "question", "answer", "alternatives")

# Generic words that should not drive a match on their own.
_GENERIC_TOKENS: Set[str] = {
    "best",
    "top",
    "good",
    "better",
    "want",
    "need",
    "know",
    "tell",
    "give",
    "please",
    "help",
    "can",
    "could",
    "would",
    "should",
    "how",
    "which",
    "what",
    "when",
    "where",
    "who",
    "why",
    "many",
    "much",
    "get",
    "make",
    "take",
    "available",
    "possible",
    "allowed",
    "required",
    "offer",
    "provide",
    "do",
    "does",
    "is",
    "are",
}

_INTENT_CATEGORIES: Dict[str, Set[str]] = {
    "college_recommendation": {"College Recommendations"},
    "fee_enquiry": {"Fees", "Scholarships", "Education Loans"},
    "admission_enquiry": {"Admissions", "Entrance Examinations", "Eligibility"},
    "eligibility_enquiry": {"Eligibility", "Admissions", "Entrance Examinations"},
    "internship_enquiry": {"Internships"},
    "placement_enquiry": {"Placements", "College Recommendations"},
    "scholarship_enquiry": {"Scholarships", "Fees"},
    "hostel_enquiry": {"Hostel"},
    "course_enquiry": {"Engineering Courses", "Courses", "College Recommendations"},
    "exam_enquiry": {"Examinations", "Entrance Examinations"},
    "library_enquiry": {"Library"},
    "loan_enquiry": {"Education Loans", "Fees"},
    "campus_enquiry": {"Campus Facilities"},
    "timing_enquiry": {"College Timings"},
    "support_enquiry": {"Student Support", "Academic Support"},
    "contact_enquiry": {"Contact Information"},
}


class DatasetValidationError(ValueError):
    """Raised when the FAQ dataset fails schema or content validation."""


@dataclass(frozen=True)
class FAQEntry:
    """Canonical FAQ record."""

    faq_id: str
    category: str
    question: str
    answer: str
    alternatives: tuple[str, ...]


class FAQChatbot:
    """Retrieval-based FAQ chatbot using NLTK preprocessing, hybrid TF-IDF, and intent scoring."""

    def __init__(
        self,
        dataset_path: str | Path = DEFAULT_DATASET_PATH,
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        word_weight: float = 0.75,
        char_weight: float = 0.25,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0.")

        self.dataset_path = Path(dataset_path)
        self.threshold = float(threshold)
        self.word_weight = float(word_weight)
        self.char_weight = float(char_weight)
        self.faqs: List[FAQEntry] = []
        self.faq_by_id: Dict[str, FAQEntry] = {}
        self.indexed_faq_ids: List[str] = []
        self.indexed_questions: List[str] = []
        self.faq_token_sets: Dict[str, Set[str]] = {}

        self._load_and_validate_dataset()

        # Fit word-level and char-level TF-IDF once at initialization.
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            lowercase=False,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.indexed_questions)

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            lowercase=False,
        )
        self.char_tfidf_matrix = self.char_vectorizer.fit_transform(
            self.indexed_questions
        )

        # Precompute sidebar categories once instead of grouping on every GET /.
        self._categories: List[Dict[str, object]] = self._build_categories()
        self._suggested_cache: Dict[int, List[Dict[str, str]]] = {}

    def _load_and_validate_dataset(self) -> None:
        if not self.dataset_path.is_file():
            raise FileNotFoundError(f"FAQ dataset not found: {self.dataset_path}")

        try:
            with self.dataset_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                fieldnames = reader.fieldnames or []
                missing_cols = [col for col in REQUIRED_COLUMNS if col not in fieldnames]
                if missing_cols:
                    raise DatasetValidationError(
                        f"FAQ dataset missing required columns: {', '.join(missing_cols)}"
                    )
                rows = list(reader)
        except DatasetValidationError:
            raise
        except Exception as exc:
            raise DatasetValidationError(
                f"Failed to read FAQ dataset '{self.dataset_path}': {exc}"
            ) from exc

        if not rows:
            raise DatasetValidationError("FAQ dataset is empty.")

        seen_ids: set[str] = set()
        for row_idx, row in enumerate(rows):
            faq_id = (row.get("faq_id") or "").strip()
            category = (row.get("category") or "").strip()
            question = (row.get("question") or "").strip()
            answer = (row.get("answer") or "").strip()
            raw_alternatives = (row.get("alternatives") or "").strip()

            if not faq_id or not category or not question or not answer:
                raise DatasetValidationError(
                    f"Row {row_idx + 2} has empty required field(s)."
                )

            if faq_id in seen_ids:
                raise DatasetValidationError(f"Duplicate faq_id found: '{faq_id}'")
            seen_ids.add(faq_id)

            alternatives = self._parse_alternatives(raw_alternatives, faq_id, row_idx + 2)

            processed_canonical = preprocess_text(question)
            if not processed_canonical:
                raise DatasetValidationError(
                    f"FAQ '{faq_id}' canonical question produced empty preprocessed text."
                )

            entry = FAQEntry(
                faq_id=faq_id,
                category=category,
                question=question,
                answer=answer,
                alternatives=alternatives,
            )
            self.faqs.append(entry)
            self.faq_by_id[faq_id] = entry

            token_set: Set[str] = set(processed_canonical.split())

            self.indexed_faq_ids.append(faq_id)
            self.indexed_questions.append(processed_canonical)

            for alt in alternatives:
                processed_alt = preprocess_text(alt)
                if not processed_alt:
                    raise DatasetValidationError(
                        f"FAQ '{faq_id}' alternative '{alt}' produced empty preprocessed text."
                    )
                token_set.update(processed_alt.split())
                self.indexed_faq_ids.append(faq_id)
                self.indexed_questions.append(processed_alt)

            self.faq_token_sets[faq_id] = token_set - _GENERIC_TOKENS

    @staticmethod
    def _parse_alternatives(
        raw_alternatives: str, faq_id: str, line_number: int
    ) -> tuple[str, ...]:
        if not raw_alternatives:
            return ()

        try:
            parsed = json.loads(raw_alternatives)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(
                f"Invalid JSON in alternatives for '{faq_id}' (row {line_number}): {exc}"
            ) from exc

        if not isinstance(parsed, list) or not all(
            isinstance(item, str) and item.strip() for item in parsed
        ):
            raise DatasetValidationError(
                f"Alternatives for '{faq_id}' (row {line_number}) must be a JSON list of non-empty strings."
            )

        return tuple(item.strip() for item in parsed)

    @staticmethod
    def _detect_intents(token_set: Set[str]) -> Set[str]:
        """Infer lightweight query intents from preprocessed tokens."""
        intents: Set[str] = set()
        if token_set.intersection({"college", "university", "institute"}) and token_set.intersection(
            {
                "best",
                "top",
                "good",
                "better",
                "recommend",
                "choose",
                "select",
                "compare",
                "government",
                "private",
                "tier",
                "autonomous",
                "naac",
                "nba",
                "ranking",
            }
        ):
            intents.add("college_recommendation")

        if token_set.intersection({"fee", "tuition", "payment", "installment", "refund", "caution", "deposit", "tfw"}):
            intents.add("fee_enquiry")
        if token_set.intersection({"admission", "apply", "register", "counseling", "seat", "allotment", "quota", "migration"}):
            intents.add("admission_enquiry")
        if token_set.intersection({"eligibility", "eligible", "criteria", "qualification", "percentage", "gap"}):
            intents.add("eligibility_enquiry")
        if token_set.intersection({"internship", "stipend", "noc"}):
            intents.add("internship_enquiry")
        if token_set.intersection({"placement", "recruiter", "ctc", "salary", "ppo", "package"}):
            intents.add("placement_enquiry")
        if token_set.intersection({"scholarship", "waiver", "financial", "aid", "mysy", "pragati"}):
            intents.add("scholarship_enquiry")
        if token_set.intersection({"hostel", "room", "mess", "warden", "curfew", "accommodation"}):
            intents.add("hostel_enquiry")
        if token_set.intersection({"branch", "syllabus", "curriculum", "elective", "minor", "cse", "ece", "mechanical", "civil", "electrical", "cybersecurity", "biotechnology", "aerospace", "robotics", "chemical"}):
            intents.add("course_enquiry")
        if token_set.intersection({"exam", "examination", "timetable", "admit", "hall", "result", "revaluation", "rechecking", "backlog", "atkt", "cgpa", "sgpa", "transcript"}):
            intents.add("exam_enquiry")
        if token_set.intersection({"library", "book", "journal", "ebook", "borrow"}):
            intents.add("library_enquiry")
        if token_set.intersection({"loan", "bank", "collateral", "moratorium", "emi"}):
            intents.add("loan_enquiry")
        if token_set.intersection({"wifi", "canteen", "cafeteria", "bus", "transport", "parking", "atm", "auditorium", "medical", "sport"}):
            intents.add("campus_enquiry")
        if token_set.intersection({"timing", "hour", "saturday", "holiday", "vacation", "calendar"}):
            intents.add("timing_enquiry")
        if token_set.intersection({"contact", "reach", "email", "helpline", "location", "address", "helpdesk"}):
            intents.add("contact_enquiry")

        return intents

    @staticmethod
    def _is_ambiguous_college_query(token_set: Set[str]) -> bool:
        """Detect underspecified queries like 'Which college is best?' without stream/topic."""
        meaningful = token_set - _GENERIC_TOKENS
        if meaningful == {"college"} or meaningful == {"college", "university"}:
            return bool(token_set.intersection({"best", "top", "good", "better"}))
        return False

    def get_response(self, user_query: str) -> Dict[str, object]:
        """Match a user query against the FAQ index and return a structured response."""
        tokens = preprocess_tokens(user_query)
        if not tokens:
            return self._fallback_payload(similarity=0.0)

        token_set = set(tokens)
        if self._is_ambiguous_college_query(token_set):
            return {
                "answer": AMBIGUOUS_COLLEGE_RESPONSE,
                "matched": False,
                "faq_id": None,
                "category": None,
                "similarity": 0.0,
            }

        meaningful_query_tokens = token_set - _GENERIC_TOKENS
        if not meaningful_query_tokens:
            return self._fallback_payload(similarity=0.0)

        processed_query = " ".join(tokens)
        word_vec = self.vectorizer.transform([processed_query])
        if word_vec.nnz == 0:
            return self._fallback_payload(similarity=0.0)

        char_vec = self.char_vectorizer.transform([processed_query])
        word_sims = cosine_similarity(word_vec, self.tfidf_matrix).ravel()
        char_sims = cosine_similarity(char_vec, self.char_tfidf_matrix).ravel()
        hybrid_sims = self.word_weight * word_sims + self.char_weight * char_sims

        if hybrid_sims.size == 0:
            return self._fallback_payload(similarity=0.0)

        # Aggregate base hybrid and word scores by canonical faq_id.
        best_base_by_faq: Dict[str, float] = {}
        best_word_by_faq: Dict[str, float] = {}
        for idx, score in enumerate(hybrid_sims):
            faq_id = self.indexed_faq_ids[idx]
            score_val = float(score)
            word_val = float(word_sims[idx])
            if faq_id not in best_base_by_faq or score_val > best_base_by_faq[faq_id]:
                best_base_by_faq[faq_id] = score_val
            if faq_id not in best_word_by_faq or word_val > best_word_by_faq[faq_id]:
                best_word_by_faq[faq_id] = word_val

        detected_intents = self._detect_intents(token_set)
        compatible_categories: Set[str] = set()
        for intent in detected_intents:
            compatible_categories.update(_INTENT_CATEGORIES.get(intent, set()))

        best_faq_id: Optional[str] = None
        best_adjusted_score = -1.0
        best_raw_score = 0.0

        for faq in self.faqs:
            base_score = best_base_by_faq.get(faq.faq_id, 0.0)
            word_score = best_word_by_faq.get(faq.faq_id, 0.0)
            overlap = meaningful_query_tokens.intersection(self.faq_token_sets[faq.faq_id])
            if not overlap:
                continue

            # Guard against single-word accidental matches on multi-topic out-of-domain queries.
            if len(meaningful_query_tokens) >= 3 and len(overlap) == 1 and base_score < 0.55:
                continue

            if word_score < 0.18:
                continue

            adjusted = base_score
            if compatible_categories:
                if faq.category in compatible_categories:
                    adjusted += 0.06
                else:
                    adjusted -= 0.06

            if adjusted > best_adjusted_score:
                best_adjusted_score = adjusted
                best_raw_score = base_score
                best_faq_id = faq.faq_id

        if best_faq_id is None or best_adjusted_score < self.threshold:
            return self._fallback_payload(similarity=max(0.0, best_raw_score))

        matched_faq = self.faq_by_id[best_faq_id]
        return {
            "answer": matched_faq.answer,
            "matched": True,
            "faq_id": matched_faq.faq_id,
            "category": matched_faq.category,
            "similarity": round(float(min(1.0, max(0.0, best_raw_score))), 4),
        }

    @staticmethod
    def _fallback_payload(similarity: float) -> Dict[str, object]:
        return {
            "answer": FALLBACK_RESPONSE,
            "matched": False,
            "faq_id": None,
            "category": None,
            "similarity": round(float(similarity), 4),
        }

    def _build_categories(self) -> List[Dict[str, object]]:
        """Group canonical FAQ questions by category in dataset order."""
        grouped: Dict[str, List[Dict[str, str]]] = {}
        for faq in self.faqs:
            grouped.setdefault(faq.category, []).append(
                {"faq_id": faq.faq_id, "question": faq.question}
            )
        return [
            {"category": category, "questions": questions}
            for category, questions in grouped.items()
        ]

    def get_categories(self) -> List[Dict[str, object]]:
        """Return ordered FAQ categories with their canonical questions."""
        return self._categories

    def get_suggested_questions(self, limit: int = 6) -> List[Dict[str, str]]:
        """Return a diverse set of canonical suggested questions from the dataset."""
        cached = self._suggested_cache.get(limit)
        if cached is not None:
            return cached

        suggestions: List[Dict[str, str]] = []
        seen_categories: set[str] = set()
        for faq in self.faqs:
            if faq.category not in seen_categories:
                seen_categories.add(faq.category)
                suggestions.append(
                    {
                        "faq_id": faq.faq_id,
                        "category": faq.category,
                        "question": faq.question,
                    }
                )
                if len(suggestions) >= limit:
                    break
        self._suggested_cache[limit] = suggestions
        return suggestions
