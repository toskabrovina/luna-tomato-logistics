"""Tests for adaptive large neighborhood search."""

import pytest

from src import adaptive_lns
from src.adaptive_lns import adaptive_search
from src.matching import Transfer, is_valid, total_weight


@pytest.fixture
def transfers():
    return [
        Transfer(1, 1, 1, 10),
        Transfer(2, 2, 2, 15),
        Transfer(3, 3, 3, 20),
    ]


def test_preserves_valid_solution(transfers):
    initial = [0, 1, 2]

    result, history = adaptive_search(
        transfers, initial, iterations=5, seed=42
    )

    assert is_valid(transfers, result)
    assert total_weight(transfers, result) >= 45


def test_improves_empty_solution(transfers):
    result, history = adaptive_search(
        transfers, [], iterations=5, seed=42
    )

    assert is_valid(transfers, result)
    assert total_weight(transfers, result) == 45


def test_history_length(transfers):
    result, history = adaptive_search(
        transfers, [0], iterations=5, seed=42
    )

    assert len(history) == 6


def test_best_score_never_decreases(transfers):
    result, history = adaptive_search(
        transfers, [0], iterations=10, seed=42
    )

    scores = [row["best_score"] for row in history]

    assert scores == sorted(scores)


def test_rejects_invalid_initial_solution(transfers):
    with pytest.raises(ValueError):
        adaptive_search(
            transfers, [0, 0], iterations=5, seed=42
        )


def test_adaptive_destruction_rate(transfers):
    result, history = adaptive_search(
        transfers, [0, 1, 2], iterations=10, seed=42
    )

    rates = [
        row["destruction_rate"]
        for row in history
    ]

    assert rates[1] == pytest.approx(0.05)
    assert rates[4] == pytest.approx(0.10)
    assert rates[7] == pytest.approx(0.15)
    assert rates[10] == pytest.approx(0.20)