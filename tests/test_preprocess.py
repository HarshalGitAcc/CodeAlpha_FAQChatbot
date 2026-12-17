"""Unit tests for NLP preprocessing module."""

from preprocess import preprocess_text, preprocess_tokens


def test_lowercase_and_whitespace_normalization():
    result = preprocess_text("   HOW   do   I   Apply   for   ADMISSION?  ")
    assert result == "apply admission"


def test_punctuation_removal():
    result = preprocess_text("Fees, scholarships & hostel-rooms: how much?!")
    assert "fee" in result
    assert "scholarship" in result
    assert "hostel" in result
    assert "room" in result
    assert "," not in result
    assert "?" not in result


def test_negation_and_contraction_preservation():
    tokens_1 = preprocess_tokens("I don't have a hostel room")
    assert "not" in tokens_1

    tokens_2 = preprocess_tokens("I can't log in and there is no password reset")
    assert "not" in tokens_2
    assert "no" in tokens_2


def test_lemmatization():
    tokens = preprocess_tokens("Applying for undergraduate courses and scholarships")
    assert "apply" in tokens
    assert "undergraduate" in tokens
    assert "course" in tokens
    assert "scholarship" in tokens


def test_empty_and_invalid_inputs():
    assert preprocess_text("") == ""
    assert preprocess_text("   \t\n  ") == ""
    assert preprocess_text("??? !!! ---") == ""
    assert preprocess_text(None) == ""
    assert preprocess_text(12345) == ""
