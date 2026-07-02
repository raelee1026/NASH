from __future__ import annotations

import json

from nash import NASHMetric, evaluate, load_dataset
from nash.datasets import normalize_records
from tests.test_metric import FakeBackend


def test_load_dataset_from_local_json(tmp_path) -> None:
    path = tmp_path / "triplet_hard.json"
    path.write_text(
        json.dumps(
            [
                {
                    "sentence_a": {"text": "Revenue increased by 3%."},
                    "sentence_b": {"text": "Revenue increased by 4%."},
                    "sentence_c": {"text": "Revenue increased by 40%."},
                }
            ]
        ),
        encoding="utf-8",
    )

    dataset = load_dataset("numfine-triplet", data_dir=tmp_path)

    assert dataset.name == "numfine-triplet"
    assert len(dataset) == 1


def test_evaluate_triplet_protocol() -> None:
    dataset = [
        {
            "anchor": "Revenue increased by 3.56%.",
            "positive": "Revenue increased by 4%.",
            "negative": "Revenue increased by 40%.",
        }
    ]
    metric = NASHMetric(backend_type=FakeBackend(), threshold=0.1)

    result = evaluate(dataset, metric, protocol="triplet")

    assert result["protocol"] == "triplet"
    assert result["accuracy"] == 1.0


def test_normalize_records_handles_common_schemas() -> None:
    records = normalize_records(
        [
            {"s1": "Revenue rose 3%.", "s2": "Revenue rose 30%."},
            {"query": "EPS rose 10%.", "pos": "EPS rose 11%.", "neg": "EPS rose 90%."},
            {"anchor": "Margin was 40%.", "candidates": [{"sentence": "Margin was 41%."}]},
        ]
    )

    assert records[0]["sentence1"] == "Revenue rose 3%."
    assert records[1]["positive"] == "EPS rose 11%."
    assert records[2]["variants"][0]["text"] == "Margin was 41%."
