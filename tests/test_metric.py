from __future__ import annotations

import math
import json

from nash import NASH, NASHMetric, save_trace
from nash.alignment import align_numeric_mentions
from nash.extraction import extract_numeric_mentions
from nash.types import NumericMention


class FakeBackend:
    name = "fake"

    def text_similarity(self, sentences1: list[str], sentences2: list[str]) -> list[float]:
        return [1.0 if left == right else 0.8 for left, right in zip(sentences1, sentences2)]

    def encode_sentence(self, sentence: str) -> list[float]:
        return [1.0, 0.0]

    def number_embeddings(self, sentence: str, mentions: list[NumericMention]) -> list[list[float]]:
        vectors = []
        for mention in mentions:
            left_context = sentence[max(0, mention.start - 8) : mention.start].lower()
            if "$" in left_context:
                vectors.append([0.0, 1.0])
            elif mention.value >= 1900:
                vectors.append([-1.0, 0.0])
            else:
                vectors.append([1.0, 0.0])
        return vectors


class PaperFigureBackend(FakeBackend):
    def number_embeddings(self, sentence: str, mentions: list[NumericMention]) -> list[list[float]]:
        if "rose 10%" in sentence:
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        if "EPS was $10" in sentence:
            return [
                _target_vector(0.50, 0.67),
                _target_vector(0.29, 0.30),
                _target_vector(0.41, 0.27),
            ]
        return [[1.0, 0.0, 0.0] for _ in mentions]


def _target_vector(row0_similarity: float, row1_similarity: float) -> list[float]:
    remainder = max(0.0, 1.0 - row0_similarity**2 - row1_similarity**2)
    return [row0_similarity, row1_similarity, math.sqrt(remainder)]


def test_metric_prefers_small_numeric_difference() -> None:
    metric = NASH(backend=FakeBackend(), threshold=0.1)

    small = metric.score_pair("Revenue increased by 3.56%.", "Revenue increased by 4%.")
    large = metric.score_pair("Revenue increased by 3.56%.", "Revenue increased by 40%.")

    assert small.final_score > large.final_score
    assert small.masked_sentence1 == "Revenue increased by [NUM]%."
    assert small.numeric_score > large.numeric_score


def test_metric_edge_cases_for_missing_numbers() -> None:
    metric = NASH(backend=FakeBackend(), threshold=0.1)

    no_numbers = metric.score_pair("Revenue increased sharply.", "Revenue increased sharply.")
    one_sided = metric.score_pair("Revenue increased by 3%.", "Revenue increased sharply.")

    assert no_numbers.numeric_score == 1.0
    assert no_numbers.alpha == 1.0
    assert one_sided.numeric_score == 0.0


def test_contextual_gate_can_reject_year_money_alignment() -> None:
    backend = FakeBackend()
    s1 = "The outlook improved in 2025."
    s2 = "The company reported $2,025."
    mentions1 = extract_numeric_mentions(s1)
    mentions2 = extract_numeric_mentions(s2)

    matrix, alignments, _ = align_numeric_mentions(s1, s2, mentions1, mentions2, backend, threshold=0.5)

    assert matrix
    assert math.isclose(matrix[0][0], 0.0)
    assert alignments == []


def test_alignment_uses_global_greedy_one_to_one_for_paper_example() -> None:
    backend = PaperFigureBackend()
    s1 = "EPS rose 10% to $11."
    s2 = "EPS was $10 in 2024, a 25% increase."
    mentions1 = extract_numeric_mentions(s1)
    mentions2 = extract_numeric_mentions(s2)

    _, alignments, _ = align_numeric_mentions(s1, s2, mentions1, mentions2, backend, threshold=0.1)
    valid_pairs = [(alignment.source_text, alignment.target_text) for alignment in alignments if alignment.valid]

    assert valid_pairs == [("11", "10"), ("10", "25")]


def test_directional_alignment_does_not_reuse_targets() -> None:
    backend = PaperFigureBackend()
    s1 = "EPS rose 10% to 11%."
    s2 = "EPS rose 12%."
    mentions1 = extract_numeric_mentions(s1)
    mentions2 = extract_numeric_mentions(s2)

    _, alignments, _ = align_numeric_mentions(s1, s2, mentions1, mentions2, backend, threshold=0.0)
    valid_target_indices = [alignment.target_index for alignment in alignments if alignment.valid]

    assert valid_target_indices == [0]


def test_explain_trace_is_json_serializable_shape() -> None:
    metric = NASH(backend=FakeBackend(), threshold=0.1)
    trace = metric.explain("EPS was $10 in 2024.", "EPS was $11 in 2024.")

    assert trace["input"]["sentence1"] == "EPS was $10 in 2024."
    assert "numeric_alignment" in trace
    assert "baseline_comparison" in trace


def test_bidirectional_numeric_score_is_order_invariant() -> None:
    metric = NASH(backend=FakeBackend(), threshold=0.1)
    sentence_a = "EPS rose 10% to $11."
    sentence_b = "EPS was $10 in 2024, a 25% increase."

    forward = metric.score_pair(sentence_a, sentence_b)
    reverse = metric.score_pair(sentence_b, sentence_a)

    assert math.isclose(forward.numeric_score, reverse.numeric_score)
    assert math.isclose(forward.final_score, reverse.final_score)
    assert forward.alignment_matrix == [list(row) for row in zip(*reverse.alignment_matrix)]


def test_nash_metric_trace_can_be_saved(tmp_path) -> None:
    metric = NASHMetric(backend_type=FakeBackend())
    trace = metric.score("Revenue increased by 3.56%.", "Revenue increased by 4%.")
    output_path = tmp_path / "trace.json"

    trace.to_json(output_path)
    loaded = json.loads(output_path.read_text(encoding="utf-8"))

    assert loaded["metadata"]["source"] == "package"
    assert loaded["input"]["sentence1"] == "Revenue increased by 3.56%."

    output_path_2 = tmp_path / "trace2.json"
    save_trace(trace, output_path_2)
    assert output_path_2.exists()
