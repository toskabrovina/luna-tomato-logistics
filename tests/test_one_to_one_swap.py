"""Tests for one-to-one matching improvements."""

import time

from algorithms import improve_two_swap
from matching import Transfer, is_valid, total_weight


def test_one_to_one_improves_weight():
    transfers = [
        Transfer(1, 1, 1, 10.0),
        Transfer(1, 2, 2, 15.0),
    ]

    result = improve_two_swap(
        transfers, [0], time.perf_counter() + 2
    )

    assert result == [1]
    assert is_valid(transfers, result)
    assert total_weight(transfers, result) == 15.0


def test_one_to_one_rejects_worse_transfer():
    transfers = [
        Transfer(1, 1, 1, 15.0),
        Transfer(1, 2, 2, 10.0),
    ]

    result = improve_two_swap(
        transfers, [0], time.perf_counter() + 2
    )

    assert result == [0]


def test_one_to_one_rejects_multiple_conflicts():
    transfers = [
        Transfer(1, 1, 1, 10.0),
        Transfer(2, 2, 2, 10.0),
        Transfer(1, 2, 3, 15.0),
    ]

    result = improve_two_swap(
        transfers, [0, 1], time.perf_counter() + 2
    )

    assert result == [0, 1]
    assert is_valid(transfers, result)