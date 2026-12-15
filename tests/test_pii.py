"""PII masking: the three Indian ID shapes, the two contact shapes, and the
promise that ordinary numbers survive untouched."""

import pytest

from guardrails.pii import redact


def test_email_is_masked():
    result = redact("Write to arjun.reddy@zyrodynamics.example about it.")
    assert result.text == "Write to [EMAIL_REDACTED] about it."
    assert result.findings == [{"type": "email", "count": 1}]


@pytest.mark.parametrize(
    "phone",
    ["+91 98765 43210", "+919876543210", "9876543210", "09876543210"],
)
def test_indian_phone_numbers_are_masked(phone):
    result = redact(f"Call me on {phone}.")
    assert "[PHONE_REDACTED]" in result.text
    assert any(f["type"] == "phone" for f in result.findings)


@pytest.mark.parametrize("aadhaar", ["4321 8765 2109", "432187652109", "4321-8765-2109"])
def test_aadhaar_numbers_are_masked(aadhaar):
    result = redact(f"My Aadhaar is {aadhaar}.")
    assert "[AADHAAR_REDACTED]" in result.text


def test_pan_is_masked():
    result = redact("PAN ABCDE1234F is on the form.")
    assert result.text == "PAN [PAN_REDACTED] is on the form."


def test_several_kinds_in_one_message_are_all_masked():
    result = redact(
        "Aadhaar 4321 8765 2109, PAN ABCDE1234F, phone +91 98765 43210, "
        "email priya@example.com."
    )
    assert result.total == 4
    assert {f["type"] for f in result.findings} == {"aadhaar", "pan", "phone", "email"}


@pytest.mark.parametrize(
    "text",
    [
        "I get 22 days of casual leave.",
        "The hotel limit is Rs 4500 per night in 2026.",
        "Grade G3 band is 12 to 18 LPA.",
        "Probation is six months.",
    ],
)
def test_benign_numbers_are_not_masked(text):
    assert redact(text).text == text


def test_pii_never_reaches_the_model(retriever_factory, chain_factory, leave_docs):
    """The redaction happens before retrieval and before the prompt."""
    from rag_core import answer_question

    retriever = retriever_factory(leave_docs)
    chain = chain_factory("You get 18 days of earned leave.")

    _, _, info = answer_question(
        "My email is priya@example.com, how many earned leave days do I get?",
        retriever,
        chain,
    )

    assert "priya@example.com" not in info["question_sent"]
    assert "priya@example.com" not in chain.calls[0]["question"]
    assert "priya@example.com" not in retriever.queries[0]
    assert info["pii"] == [{"type": "email", "count": 1}]
