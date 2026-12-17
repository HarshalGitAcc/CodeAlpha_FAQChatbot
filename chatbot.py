"""TF-IDF and cosine similarity FAQ matching engine for QueryBridge."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocess import preprocess_text

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "data" / "faqs.csv"
DEFAULT_SIMILARITY_THRESHOLD = 0.40
FALLBACK_RESPONSE = (
    "I couldn't find a reliable answer to that question. "
    "Try rephrasing it or ask about admissions, courses, fees, "
    "scholarships or campus facilities."
)

REQUIRED_COLUMNS = ("faq_id", "category", "question", "answer", "alternatives")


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
    """Retrieval-based FAQ chatbot using NLTK preprocessing, TF-IDF, and cosine similarity."""

    def __init__(
        self,
        dataset_path: str | Path = DEFAULT_DATASET_PATH,
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0.")

        self.dataset_path = Path(dataset_path)
        self.threshold = float(threshold)
        self.faqs: List[FAQEntry] = []
        self.faq_by_id: Dict[str, FAQEntry] = {}
        self.indexed_faq_ids: List[str] = []
        self.indexed_questions: List[str] = []

        self._load_and_validate_dataset()

        # Fit TF-IDF once at initialization on preprocessed canonical + alternative questions.
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            lowercase=False,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.indexed_questions)

    def _load_and_validate_dataset(self) -> None:
        if not self.dataset_path.is_file():
            raise FileNotFoundError(f"FAQ dataset not found: {self.dataset_path}")

        try:
            df = pd.read_csv(self.dataset_path, dtype=str, keep_default_na=False)
        except Exception as exc:
            raise DatasetValidationError(
                f"Failed to read FAQ dataset '{self.dataset_path}': {exc}"
            ) from exc

        missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing_cols:
            raise DatasetValidationError(
                f"FAQ dataset missing required columns: {', '.join(missing_cols)}"
            )

        if df.empty:
            raise DatasetValidationError("FAQ dataset is empty.")

        seen_ids: set[str] = set()
        for row_idx, row in df.iterrows():
            faq_id = row["faq_id"].strip()
            category = row["category"].strip()
            question = row["question"].strip()
            answer = row["answer"].strip()
            raw_alternatives = row["alternatives"].strip()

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

            # Index canonical question and each alternative phrasing separately,
            # mapping all back to the canonical faq_id.
            self.indexed_faq_ids.append(faq_id)
            self.indexed_questions.append(processed_canonical)

            for alt in alternatives:
                processed_alt = preprocess_text(alt)
                if not processed_alt:
                    raise DatasetValidationError(
                        f"FAQ '{faq_id}' alternative '{alt}' produced empty preprocessed text."
                    )
                self.indexed_faq_ids.append(faq_id)
                self.indexed_questions.append(processed_alt)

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

    def get_response(self, user_query: str) -> Dict[str, object]:
        """Match a user query against the FAQ index and return a structured response."""
        processed_query = preprocess_text(user_query)
        if not processed_query:
            return self._fallback_payload(similarity=0.0)

        query_vector = self.vectorizer.transform([processed_query])
        if query_vector.nnz == 0:
            return self._fallback_payload(similarity=0.0)

        similarities = cosine_similarity(query_vector, self.tfidf_matrix).ravel()
        if similarities.size == 0:
            return self._fallback_payload(similarity=0.0)

        # Aggregate by canonical faq_id using the maximum similarity score.
        best_scores_by_faq: Dict[str, float] = {}
        for idx, score in enumerate(similarities):
            faq_id = self.indexed_faq_ids[idx]
            score_val = float(score)
            if faq_id not in best_scores_by_faq or score_val > best_scores_by_faq[faq_id]:
                best_scores_by_faq[faq_id] = score_val

        # Deterministic selection: highest score, then original FAQ order (via index in self.faqs).
        best_faq_id: Optional[str] = None
        best_score = -1.0
        for faq in self.faqs:
            score_val = best_scores_by_faq.get(faq.faq_id, 0.0)
            if score_val > best_score:
                best_score = score_val
                best_faq_id = faq.faq_id

        if best_faq_id is None or best_score < self.threshold:
            return self._fallback_payload(similarity=max(0.0, best_score))

        matched_faq = self.faq_by_id[best_faq_id]
        return {
            "answer": matched_faq.answer,
            "matched": True,
            "faq_id": matched_faq.faq_id,
            "category": matched_faq.category,
            "similarity": round(float(best_score), 4),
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

    def get_categories(self) -> List[Dict[str, object]]:
        """Return ordered FAQ categories with their canonical questions."""
        grouped: Dict[str, List[Dict[str, str]]] = {}
        for faq in self.faqs:
            grouped.setdefault(faq.category, []).append(
                {"faq_id": faq.faq_id, "question": faq.question}
            )
        return [
            {"category": category, "questions": questions}
            for category, questions in grouped.items()
        ]

    def get_suggested_questions(self, limit: int = 6) -> List[Dict[str, str]]:
        """Return a diverse set of canonical suggested questions from the dataset."""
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
        return suggestions
