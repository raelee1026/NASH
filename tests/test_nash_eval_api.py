from __future__ import annotations

import json

from nash_eval import evaluate, export_web_json, load_dataset


def fake_score(sentence1: str, sentence2: str) -> dict[str, object]:
    return {
        "sentence1": sentence1,
        "sentence2": sentence2,
        "baseline_score": 0.8,
        "nash_score": 0.7,
        "text_score": 0.9,
        "numeric_score": 0.6,
        "masked_sentence1": sentence1,
        "masked_sentence2": sentence2,
        "numbers_sentence1": [],
        "numbers_sentence2": [],
        "alignment": {"matrix": [], "selected_alignment_edges": []},
    }


def test_load_dataset_supports_required_numfine_names() -> None:
    triplet = load_dataset("numfine_triplet", split="test")
    crosspair = load_dataset("numfine_crosspair", split="test")
    listwise = load_dataset("numfine_listwise", split="test")

    assert triplet.records[0]["sentence_a"]["text"]
    assert crosspair.records[0]["sentence_d"]["text"]
    assert listwise.records[0]["candidates"]


def test_evaluate_triplet_exports_web_json(tmp_path) -> None:
    dataset = load_dataset("numfine_triplet", split="test")
    result = evaluate(dataset, "triplet", scorer=fake_score, limit=1)
    out_path = tmp_path / "triplet_result.json"

    export_web_json(result, str(out_path))
    payload = json.loads(out_path.read_text(encoding="utf-8"))

    assert payload["kind"] == "nash_evaluation_results"
    assert payload["task"] == "triplet"
    assert payload["rows"][0]["anchor"]
    assert payload["rows"][0]["s1"]
    assert payload["rows"][0]["s2"]
    assert [pair["label"] for pair in payload["rows"][0]["pair_results"]] == ["Anchor vs S1", "Anchor vs S2"]


def test_evaluate_crosspair_and_listwise_shapes() -> None:
    crosspair = evaluate(load_dataset("crosspair", split="test"), "crosspair", scorer=fake_score, limit=1)
    listwise = evaluate(load_dataset("listwise", split="test"), "listwise", scorer=fake_score, limit=1)

    assert [pair["label"] for pair in crosspair["rows"][0]["pair_results"]] == ["Pair A", "Pair B"]
    assert listwise["rows"][0]["anchor"]
    assert listwise["rows"][0]["pair_results"][0]["label"] == "Candidate 1"
