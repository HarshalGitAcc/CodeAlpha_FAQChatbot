"""Unit tests for NLP preprocessing module."""

from preprocess import preprocess_text, preprocess_tokens


def test_lowercase_and_whitespace_normalization():
    result = preprocess_text("   HOW   do   I   Apply   for   ADMISSION?  ")
    assert result == "how apply admission"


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


def test_spelling_correction_and_protected_terms():
    tokens = preprocess_tokens("which collage is best for enginering and scholership?")
    assert "college" in tokens
    assert "engineer" in tokens
    assert "scholarship" in tokens

    # Do not corrupt 'collage' when used in an art/photo context
    photo_tokens = preprocess_tokens("how to make a photo collage")
    assert "collage" in photo_tokens

    # Protected acronyms and exam names remain intact
    exam_tokens = preprocess_tokens("gujcet and josaa counseling for btech")
    assert "gujcet" in exam_tokens
    assert "josaa" in exam_tokens
    assert "btech" in exam_tokens


def test_abbreviation_normalization_and_context():
    btech_tokens = preprocess_tokens("best clg for b.tech in cse and ai/ml")
    assert "college" in btech_tokens
    assert "btech" in btech_tokens
    assert "bachelor" in btech_tokens
    assert "technology" in btech_tokens
    assert "computer" in btech_tokens
    assert "artificial" in btech_tokens

    # Pronoun 'it' should NOT become 'information technology'
    pronoun_tokens = preprocess_tokens("is it possible to get a refund?")
    assert "information" not in pronoun_tokens

    # Branch 'it' in educational context SHOULD expand
    branch_tokens = preprocess_tokens("cse vs it branch placements")
    assert "information" in branch_tokens
    assert "technology" in branch_tokens
