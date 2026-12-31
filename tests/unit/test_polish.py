from itertools import chain, pairwise

import numpy as np
import pytest

from planner.polish import polish

CHANCE = np.random.default_rng(5)
SPOTS = CHANCE.uniform(0, 1000, (41, 2))
MATRIX = np.rint(np.hypot(*(SPOTS[:, None] - SPOTS[None]).transpose(2, 0, 1))).astype(int)
SERVICE = 60
START = [list(range(first, 41, 4)) for first in range(1, 5)]


def lengths(orders):
    paths = [[0, *order, 0] for order in orders]
    return [
        sum(MATRIX[a, b] for a, b in pairwise(path)) + SERVICE * len(order)
        for path, order in zip(paths, orders, strict=True)
    ]


@pytest.mark.parametrize("balanced", [True, False])
def test_hasil_lebih_baik_dan_titiknya_tetap(balanced):
    result = polish(START, MATRIX, SERVICE, 0.4, balanced)
    measure = max if balanced else sum
    assert measure(lengths(result)) < 0.7 * measure(lengths(START))
    assert sorted(chain(*result)) == list(range(1, 41))


def test_semua_batas_dipatuhi():
    loads = [0] + [2] * 40
    capacities = (24, 20, 20, 20)
    result = polish(
        START,
        MATRIX,
        SERVICE,
        0.4,
        balanced=False,
        shift=max(lengths(START)),
        max_stops=11,
        loads=loads,
        capacities=capacities,
    )
    assert max(lengths(result)) <= max(lengths(START))
    assert max(map(len, result)) <= 11
    assert all(2 * len(order) <= limit for order, limit in zip(result, capacities, strict=True))


def test_rencana_awal_tidak_diubah():
    before = [order[:] for order in START]
    polish(START, MATRIX, SERVICE, 0.05)
    assert before == START


@pytest.mark.parametrize("orders", [[[1], []], [[], [2, 1]], [[1, 2, 3], []]])
def test_rencana_sangat_kecil(orders):
    result = polish(orders, MATRIX, SERVICE, 0.05)
    assert sorted(chain(*result)) == sorted(chain(*orders))
