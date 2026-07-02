from nash.extraction import extract_numeric_mentions


def test_extract_required_numeric_forms() -> None:
    sentence = "Rates fell -4.5%, then +12.3 after $10M, 1,000 shares, .260 beta, 25 bps, and 3rd quarter."

    mentions = extract_numeric_mentions(sentence)
    texts = [mention.text for mention in mentions]
    values = [mention.value for mention in mentions]

    assert "-4.5" in texts
    assert "+12.3" in texts
    assert "10M" in texts
    assert "1,000" in texts
    assert ".260" in texts
    assert "25" in texts
    assert "3rd" in texts
    assert -4.5 in values
    assert 12.3 in values
    assert 10.0 in values
    assert 1000.0 in values
    assert 0.260 in values
    assert 25.0 in values
    assert 3.0 in values


def test_extraction_preserves_offsets() -> None:
    sentence = "Revenue increased by 15%."
    mention = extract_numeric_mentions(sentence)[0]

    assert sentence[mention.start : mention.end] == "15"
    assert mention.unit is None
    assert mention.category is None


def test_extract_quarter_number_as_numeric_mention() -> None:
    sentence = "Revenue increased by 3.5% in Q2."
    mentions = extract_numeric_mentions(sentence)

    assert [(mention.text, mention.value) for mention in mentions] == [("3.5", 3.5), ("2", 2.0)]
    assert sentence[mentions[1].start : mentions[1].end] == "2"
