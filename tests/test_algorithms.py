
"""Teste per algoritmet Greedy dhe Local Search."""

import time

import pytest

from matching import Transfer, is_valid, total_weight
from algorithms import greedy_indices, improve_two_swap


def test_greedy_empty_input():
    assert greedy_indices([]) == []


def test_greedy_ignores_non_positive_weights():
    transfers = [
        Transfer(1, 1, 1, -5.0),
        Transfer(2, 2, 2, 0.0),
        Transfer(3, 3, 3, 8.0),
    ]

    assert greedy_indices(transfers) == [2]


def test_greedy_selects_all_compatible_transfers():
    transfers = [
        Transfer(1, 1, 1, 5.0),
        Transfer(2, 2, 2, 10.0),
        Transfer(3, 3, 3, 7.0),
    ]

    selected = greedy_indices(transfers)

    assert is_valid(transfers, selected)
    assert total_weight(transfers, selected) == pytest.approx(22.0)


def test_two_swap_improves_greedy():
    transfers = [
        Transfer(1, 1, 1, 10.0),
        Transfer(1, 2, 2, 7.0),
        Transfer(2, 1, 3, 7.0),
    ]

    greedy = greedy_indices(transfers)
    improved = improve_two_swap(
        transfers, greedy, time.perf_counter() + 2.0
    )

    assert is_valid(transfers, improved)
    assert total_weight(transfers, greedy) == 10.0
    assert total_weight(transfers, improved) == 14.0


def test_two_swap_preserves_good_solution():
    transfers = [
        Transfer(1, 1, 1, 10.0),
        Transfer(2, 2, 2, 8.0),
    ]

    greedy = greedy_indices(transfers)
    improved = improve_two_swap(
        transfers, greedy, time.perf_counter() + 2.0
    )

    assert is_valid(transfers, improved)
    assert total_weight(transfers, improved) == 18.0


def test_two_swap_empty_input():
    assert improve_two_swap(
        [], [], time.perf_counter() + 2.0
    ) == []

