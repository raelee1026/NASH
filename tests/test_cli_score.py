from __future__ import annotations

from nash.cli.score import load_pairs


def test_load_triplet_file_expands_anchor_s1_and_s2() -> None:
    pairs = load_pairs("data/triplet_test.json", task="triplet")

    assert len(pairs) == 8
    assert pairs[0]["task"] == "triplet"
    assert pairs[0]["role"] == "s1"
    assert pairs[1]["role"] == "s2"


def test_load_crosspair_and_listwise_test_files() -> None:
    crosspair_pairs = load_pairs("data/crosspair_test.json", task="crosspair")
    listwise_pairs = load_pairs("data/listwise_test.json", task="listwise")

    assert len(crosspair_pairs) == 6
    assert crosspair_pairs[0]["role"] == "pair_a"
    assert len(listwise_pairs) == 27
    assert listwise_pairs[0]["role"] == "candidate_1"
