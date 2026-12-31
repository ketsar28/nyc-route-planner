"""Merapikan rute dengan melepas beberapa titik lalu menyisipkannya lagi di tempat terbaik.

OR-Tools dalam dua detik sering berhenti jauh dari susunan terbaik, karena tujuan "semua
cepat selesai" hanya menilai kendaraan yang paling lama. Cara ini (ruin and recreate)
menilai semua kendaraan sekaligus, sehingga hasilnya jauh lebih baik dalam waktu yang sama.
"""

import math
import random
from collections.abc import Callable
from itertools import pairwise
from time import perf_counter

import numpy as np

DEPOT = 0
MAX_REMOVED = 14
# Suhu awal dan akhir, sebagai bagian dari nilai rencana. Makin tinggi makin berani mencoba
# susunan yang sementara lebih buruk.
WARM, COLD = 0.012, 0.0003


class _Routes:
    """Urutan titik tiap kendaraan beserta lama tugasnya."""

    def __init__(self, orders: list[list[int]], matrix: np.ndarray, service: int) -> None:
        self.orders, self.matrix, self.service = orders, matrix, service
        self.lengths = [self.length(order) for order in orders]

    def length(self, order: list[int]) -> int:
        if not order:
            return 0
        path = [DEPOT, *order, DEPOT]
        drive = sum(self.matrix.item(a, b) for a, b in pairwise(path))
        return drive + self.service * len(order)

    def copy(self) -> "_Routes":
        twin = object.__new__(_Routes)
        twin.orders, twin.lengths = [order[:] for order in self.orders], self.lengths[:]
        twin.matrix, twin.service = self.matrix, self.service
        return twin


def polish(
    orders: list[list[int]],
    matrix: np.ndarray,
    service: int,
    seconds: float,
    balanced: bool = True,
    shift: int | None = None,
    max_stops: int | None = None,
    loads: list[int] | None = None,
    capacities: tuple[int, ...] = (),
    on_better: Callable[[list[list[int]]], None] | None = None,
) -> list[list[int]]:
    """Susunan yang sama baik atau lebih baik daripada `orders`, untuk titik yang sama."""
    count = sum(map(len, orders))
    if count < 3:
        return orders
    chance = random.Random(1)
    vehicles = len(orders)
    near = np.argsort(matrix + matrix.T, axis=1, kind="stable")
    loads = loads or [1] * len(matrix)
    room = np.array(capacities) if capacities else None

    def value(routes: _Routes) -> float:
        total = sum(routes.lengths)
        return max(routes.lengths) + 0.15 * total / vehicles if balanced else total

    current = _Routes([order[:] for order in orders], matrix, service)
    best, best_value = current.copy(), value(current)
    current_value = best_value
    begin = perf_counter()
    while (now := perf_counter()) < begin + seconds:
        trial = current.copy()
        removed = _ruin(trial, near, chance, count)
        limit = max(best.lengths) * 0.985 if balanced else math.inf
        if not _recreate(trial, removed, chance, limit, shift, max_stops, loads, room):
            continue
        trial_value = value(trial)
        heat = WARM * (COLD / WARM) ** ((now - begin) / seconds) * best_value
        if trial_value < current_value - heat * math.log(chance.random() or 1e-9):
            current, current_value = trial, trial_value
            if trial_value < best_value:
                best, best_value = trial.copy(), trial_value
                if on_better:
                    on_better([order[:] for order in best.orders])
    return best.orders


def _ruin(routes: _Routes, near: np.ndarray, chance: random.Random, count: int) -> list[int]:
    """Melepas sekelompok titik yang berdekatan."""
    center = chance.randint(1, len(near) - 1)
    size = min(count - 1, chance.randint(2, MAX_REMOVED))
    pool = [int(node) for node in near[center, : size * 2] if node != DEPOT]
    wanted = set(chance.sample(pool, min(size, len(pool))))
    removed = []
    for vehicle, order in enumerate(routes.orders):
        gone = [node for node in order if node in wanted]
        if gone:
            removed += gone
            routes.orders[vehicle] = [node for node in order if node not in wanted]
            routes.lengths[vehicle] = routes.length(routes.orders[vehicle])
    return removed


def _recreate(routes, removed, chance, limit, shift, max_stops, loads, room) -> bool:
    """Menyisipkan titik satu per satu di posisi termurah. False bila ada yang tidak muat."""
    matrix, service = routes.matrix, routes.service
    if chance.random() < 0.5:
        chance.shuffle(removed)
    else:  # titik yang jauh dari depot lebih sulit ditempatkan, jadi didahulukan
        removed.sort(key=lambda node: -matrix.item(DEPOT, node))

    starts, ends, owners, places = [], [], [], []
    for vehicle, order in enumerate(routes.orders):
        starts += [DEPOT, *order]
        ends += [*order, DEPOT]
        owners += [vehicle] * (len(order) + 1)
        places += range(len(order) + 1)
    size, extra = len(starts), len(removed)
    start, end, owner = (np.array(x + [0] * extra) for x in (starts, ends, owners))
    base = matrix[start, end]
    lengths = np.array(routes.lengths)
    if max_stops is not None:
        counts = np.array([len(order) for order in routes.orders])
    if room is not None:
        carried = np.array([sum(loads[node] for node in order) for order in routes.orders])

    for node in removed:
        cost = matrix[start[:size], node] + matrix[node, end[:size]] - base[:size]
        new = lengths[owner[:size]] + cost + service
        score = cost + 4.0 * np.maximum(new - limit, 0) if limit < math.inf else cost * 1.0
        if shift is not None:
            score = np.where(new > shift, np.inf, score)
        if max_stops is not None:
            score = np.where(counts[owner[:size]] >= max_stops, np.inf, score)
        if room is not None:
            full = carried[owner[:size]] + loads[node] > room[owner[:size]]
            score = np.where(full, np.inf, score)
        # Sesekali posisi terbaik dilewati, supaya pencarian tidak berputar di tempat.
        spot = int(score.argmin())
        if chance.random() < 0.03:
            second = np.where(np.arange(size) == spot, np.inf, score)
            if np.isfinite(second.min()):
                spot = int(second.argmin())
        if not np.isfinite(score[spot]):
            return False
        vehicle = int(owner[spot])
        lengths[vehicle] = new[spot]
        if max_stops is not None:
            counts[vehicle] += 1
        if room is not None:
            carried[vehicle] += loads[node]
        start[size], end[size], owner[size] = node, end[spot], vehicle
        end[spot] = node
        base[spot] = matrix[start[spot], node]
        base[size] = matrix[node, end[size]]
        size += 1

    _rebuild(routes, start[:size], end[:size], owner[:size])
    routes.lengths = lengths.tolist()
    return True


def _rebuild(routes: _Routes, start, end, owner) -> None:
    follow = {int(a): int(b) for a, b in zip(start, end, strict=True) if a != DEPOT}
    for a, b, vehicle in zip(start.tolist(), end.tolist(), owner.tolist(), strict=True):
        if a == DEPOT:
            order, node = [], b
            while node != DEPOT:
                order.append(node)
                node = follow[node]
            routes.orders[vehicle] = order
