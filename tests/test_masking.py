from nash.extraction import extract_numeric_mentions
from nash.masking import mask_numbers


def test_mask_numbers_preserves_punctuation_and_units() -> None:
    sentence = "Revenue increased by 15%."
    assert mask_numbers(sentence) == "Revenue increased by [NUM]%."


def test_mask_numbers_preserves_currency_and_suffix() -> None:
    sentence = "Earnings reached $10M, up from .260."
    mentions = extract_numeric_mentions(sentence)

    assert mask_numbers(sentence, mentions) == "Earnings reached $[NUM], up from [NUM]."


def test_mask_numbers_preserves_quarter_prefix() -> None:
    sentence = "Revenue increased by 3.5% in Q2."

    assert mask_numbers(sentence) == "Revenue increased by [NUM]% in Q[NUM]."
