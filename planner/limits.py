"""Jatah pemakaian per pengunjung, supaya satu orang tidak menghabiskan kemampuan server."""

import time
from collections.abc import Callable
from threading import Lock

from planner.errors import BusyError

MAX_KEYS = 1000


class Quota:
    """Paling banyak `limit` pemakaian setiap `seconds` detik untuk satu kunci."""

    def __init__(self, limit: int, seconds: float, clock: Callable[[], float] = time.monotonic):
        self.limit, self.seconds, self._clock = limit, seconds, clock
        self._used: dict[str, tuple[float, int]] = {}
        self._lock = Lock()

    def take(self, key: str, amount: int = 1) -> None:
        with self._lock:
            now = self._clock()
            if len(self._used) >= MAX_KEYS:
                self._used = {k: v for k, v in self._used.items() if now - v[0] < self.seconds}
            began, used = self._used.get(key, (now, 0))
            if now - began >= self.seconds:
                began, used = now, 0
            if used + amount > self.limit:
                raise BusyError("Permintaan Anda terlalu banyak. Coba lagi beberapa menit lagi.")
            self._used[key] = began, used + amount
