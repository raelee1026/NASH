from nash.numeric_similarity import magnitude_similarity


def test_identical_values_are_near_one() -> None:
    assert magnitude_similarity(10.0, 10.0) == 1.0


def test_small_difference_scores_higher_than_large_difference() -> None:
    assert magnitude_similarity(3.56, 4.0) > magnitude_similarity(3.56, 40.0)
