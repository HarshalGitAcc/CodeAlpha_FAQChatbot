"""Unit tests for TF-IDF FAQ matching engine."""

from pathlib import Path

import pytest

from chatbot import DatasetValidationError, FALLBACK_RESPONSE, FAQChatbot


@pytest.fixture(scope="module")
def bot():
    return FAQChatbot()


def test_dataset_loaded_over_200_faqs(bot):
    assert len(bot.faqs) >= 230
    assert len(bot.get_categories()) >= 14


def test_exact_faq_match(bot):
    res = bot.get_response("How do I apply for admission?")
    assert res["matched"] is True
    assert res["faq_id"] == "ADM001"
    assert res["category"] == "Admissions"
    assert res["similarity"] >= 0.9


def test_case_and_punctuation_insensitivity(bot):
    res = bot.get_response("  HOW DO I APPLY FOR ADMISSION???  ")
    assert res["matched"] is True
    assert res["faq_id"] == "ADM001"


def test_alternative_to_canonical_mapping(bot):
    res = bot.get_response("What are the fee payment options?")
    assert res["matched"] is True
    assert res["faq_id"] == "FEE001"
    assert res["category"] == "Fees"


def test_paraphrase_matching(bot):
    res = bot.get_response("What are the options for paying my college fees?")
    assert res["matched"] is True
    assert res["faq_id"] == "FEE001"


def test_unrelated_and_unknown_vocabulary_fallback(bot):
    res = bot.get_response("What is the weather forecast in Tokyo tomorrow?")
    assert res["matched"] is False
    assert res["faq_id"] is None
    assert res["category"] is None
    assert res["answer"] == FALLBACK_RESPONSE

    res_unknown = bot.get_response("xyzzyx qwertyuiop asdfghjkl")
    assert res_unknown["matched"] is False
    assert res_unknown["similarity"] == 0.0


def test_empty_query_returns_fallback(bot):
    res = bot.get_response("   ")
    assert res["matched"] is False
    assert res["similarity"] == 0.0
    assert res["answer"] == FALLBACK_RESPONSE


def test_threshold_behavior():
    strict_bot = FAQChatbot(threshold=0.99)
    res = strict_bot.get_response("admission portal application")
    assert res["matched"] is False
    assert res["answer"] == FALLBACK_RESPONSE


def test_malformed_dataset_missing_column(tmp_path: Path):
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("faq_id,question,answer\nA1,Hello?,World\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError):
        FAQChatbot(dataset_path=bad_csv)


def test_malformed_dataset_duplicate_id(tmp_path: Path):
    bad_csv = tmp_path / "dup.csv"
    bad_csv.write_text(
        "faq_id,category,question,answer,alternatives\n"
        'ADM001,Admissions,How to apply?,Visit portal,"[]"\n'
        'ADM001,Admissions,When to apply?,Check calendar,"[]"\n',
        encoding="utf-8",
    )
    with pytest.raises(DatasetValidationError, match="Duplicate faq_id"):
        FAQChatbot(dataset_path=bad_csv)


def test_malformed_dataset_invalid_alternatives_json(tmp_path: Path):
    bad_csv = tmp_path / "bad_json.csv"
    bad_csv.write_text(
        "faq_id,category,question,answer,alternatives\n"
        'ADM001,Admissions,How to apply?,Visit portal,"not-json"\n',
        encoding="utf-8",
    )
    with pytest.raises(DatasetValidationError, match="Invalid JSON"):
        FAQChatbot(dataset_path=bad_csv)


@pytest.mark.parametrize(
    "query,expected_category",
    [
        ("which collage is best for the b.tech?", "College Recommendations"),
        ("best clg for btech", "College Recommendations"),
        ("how to get admision in engineering", "Admissions"),
        ("what is the fees for btech", "Fees"),
        ("can i get scholership", "Scholarships"),
        ("when should i apply for internship", "Internships"),
        ("which college has good placements", "College Recommendations"),
        ("hostel available?", "Hostel"),
    ],
)
def test_reported_and_regression_in_domain_queries(bot, query, expected_category):
    res = bot.get_response(query)
    assert res["matched"] is True
    assert res["category"] == expected_category


@pytest.mark.parametrize(
    "query",
    [
        "what is today's stock market price",
        "what is the weather today",
        "asdfghjkl",
    ],
)
def test_regression_out_of_domain_fallbacks(bot, query):
    res = bot.get_response(query)
    assert res["matched"] is False
    assert res["faq_id"] is None
    assert res["category"] is None


def test_ambiguous_college_query_clarification(bot):
    res = bot.get_response("Which college is best?")
    assert res["matched"] is False
    assert "engineering" in res["answer"].lower()
