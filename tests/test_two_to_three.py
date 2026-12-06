"""Tests for two-to-three matching swaps."""

import time

from matching import Transfer, is_valid, total_weight
from two_to_three import improve_two_to_three


def test_two_to_three_improves_weight():
    transfers = [
        Transfer(1, 1, 1, 10.0),
        Transfer(2, 2, 2, 10.0),
        Transfer(1, 2, 3, 9.0),
        Transfer(2, 3, 1, 9.0),
        Transfer(3, 1, 2, 9.0),
    ]

    result = improve_two_to_three(
        transfers, [0, 1], time.perf_counter() + 2
    )

    assert result == [2, 3, 4]
    assert is_valid(transfers, result)
    assert total_weight(transfers, result) == 27.0


def test_two_to_three_rejects_worse_solution():
    transfers = [
        Transfer(1, 1, 1, 20.0),
        Transfer(2, 2, 2, 20.0),
        Transfer(1, 2, 3, 9.0),
        Transfer(2, 3, 1, 9.0),
        Transfer(3, 1, 2, 9.0),
    ]

    result = improve_two_to_three(
        transfers, [0, 1], time.perf_counter() + 2
    )

    assert result == [0, 1]


def test_two_to_three_empty():
    result = improve_two_to_three(
        [], [], time.perf_counter() + 2
    )

    assert result == []


def test_two_to_three_expired_deadline():
    transfers = [
        Transfer(1, 1, 1, 10.0),
    ]

    result = improve_two_to_three(
        transfers, [0], time.perf_counter() - 1
    )

    assert result == [0]