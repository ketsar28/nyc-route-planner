"""Alur lengkap dari titik menjadi rencana. Dipakai aplikasi web dan REST API."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from math import ceil
from threading import BoundedSemaphore

import numpy as np
import pandas as pd

from planner.errors import BusyError, PlannerError
from planner.geo import in_service_area
from planner.optimizer import (
    DEPOT,
    Orders,
    Plan,
    Settings,
    follows_rules,
    manual_plan,
    optimize,
    retime,
)
from planner.predictor import DurationPredictor
from planner.stops import minutes_of


@dataclass
class RoutePlan:
    """Hasil optimisasi beserta pembandingnya."""

    plan: Plan
    manual: Plan
    points: np.ndarray
    comparable: bool = True
    skip_reasons: dict[int, str] = field(default_factory=dict)

    @staticmethod
    def _saving(before: int, after: int) -> float:
        return 100 * (before - after) / before if before else 0.0

    @property
    def drive_saving(self) -> float:
        """Penghematan waktu di jalan dibanding cara manual, dalam persen."""
        return self._saving(self.manual.drive_seconds, self.plan.drive_seconds)

    @property
    def finish_saving(self) -> float:
        """Seberapa cepat armada selesai dibanding cara manual, dalam persen."""
        return self._saving(self.manual.finish_seconds, self.plan.finish_seconds)


def orders_from(stops: pd.DataFrame, hour: int) -> Orders:
    """Membaca kolom load, opens, dan closes bila ada. Muatan kosong dihitung satu."""
    loads: tuple[int, ...] = ()
    if "load" in stops:
        loads = tuple(int(value) for value in stops["load"].fillna(1))
    windows: tuple[tuple[int, int] | None, ...] = ()
    if "opens" in stops and "closes" in stops:
        pairs = [
            (minutes_of(opens), minutes_of(closes))
            for opens, closes in zip(stops["opens"], stops["closes"], strict=True)
        ]
        if any(pair != (None, None) for pair in pairs):
            windows = tuple(_since_start(opens, closes, hour * 60) for opens, closes in pairs)
    return Orders(loads, windows)


def _since_start(opens: int | None, closes: int | None, start: int) -> tuple[int, int] | None:
    if opens is None and closes is None:
        return None
    first = 0 if opens is None else max(0, opens - start) * 60
    last = 24 * 3600 if closes is None else (closes - start) * 60
    return first, last


def average_hours(hourly: np.ndarray, seconds: int) -> np.ndarray:
    """Waktu tempuh rata-rata selama `seconds` pertama sejak armada berangkat."""
    return np.rint(hourly[: max(1, ceil(seconds / 3600))].mean(axis=0)).astype(int)


def _skip_reason(node: int, matrix: np.ndarray, settings: Settings, orders: Orders) -> str:
    if settings.capacities and orders.load(node) > max(settings.capacities):
        return "muatannya melebihi kapasitas semua kendaraan"
    window = orders.window(node)
    if window and window[1] < 0:
        return "jamnya sudah lewat saat armada berangkat"
    if window and window[1] < matrix[DEPOT, node]:
        return "tidak terkejar sebelum jam tutupnya"
    if window and window[0] > settings.shift_seconds:
        return "baru buka setelah jam kerja selesai"
    return "tidak muat dalam aturan ini"


# Pencarian rute memakai satu inti prosesor penuh. Tanpa batas, beberapa pengunjung
# sekaligus bisa membuat seluruh server tidak menjawab.
MAX_SEARCHES = 2
MAX_WAIT = 25  # detik
_searches = BoundedSemaphore(MAX_SEARCHES)


@contextmanager
def _search_slot():
    if not _searches.acquire(timeout=MAX_WAIT):
        raise BusyError("Sedang banyak yang menyusun rute. Coba lagi sebentar lagi.")
    try:
        yield
    finally:
        _searches.release()


@_search_slot()
def plan_routes(
    predictor: DurationPredictor,
    depot: tuple[float, float],
    stops: pd.DataFrame,
    hour: int,
    day: int,
    settings: Settings,
) -> RoutePlan:
    """Menyusun rute untuk satu depot dan daftar titik (kolom latitude, longitude).

    Jadwal memakai lalu lintas pada jam ruas itu dilalui. Pencarian rute sendiri
    memakai rata-rata selama armada bekerja, karena OR-Tools hanya mengenal satu
    waktu tempuh untuk setiap pasang titik.
    """
    if not in_service_area(*depot):
        raise PlannerError("Depot berada di luar New York City.")
    points = np.vstack([depot, stops[["latitude", "longitude"]].to_numpy(dtype=float)])
    orders = orders_from(stops, hour)
    hourly = predictor.hourly_matrices(points, hour, day, ceil(settings.shift_seconds / 3600))

    manual = manual_plan(hourly, points, settings, orders)
    start = manual if settings.goal == "seimbang" else None
    # Hanya jam yang benar-benar dilalui yang ikut dirata-rata.
    average = average_hours(
        hourly, settings.shift_seconds if orders.windows else manual.finish_seconds
    )
    plan = retime(optimize(average, settings, start, orders=orders), hourly, settings, orders)
    if not follows_rules(plan, settings, orders):
        # Jam sibuk membuat jadwalnya meleset. Dengan waktu terlama, aturan pasti ditepati.
        slowest = hourly.max(axis=0)
        plan = retime(optimize(slowest, settings, start, orders=orders), hourly, settings, orders)

    return RoutePlan(
        plan,
        manual,
        points,
        # Perbandingan hanya adil bila semua titik terlayani dan cara manual menepati aturan.
        comparable=not plan.skipped and _fair(manual, settings, orders),
        skip_reasons={
            node: _skip_reason(node, hourly[0], settings, orders) for node in plan.skipped
        },
    )


def _fair(manual: Plan, settings: Settings, orders: Orders) -> bool:
    """Jam kerja tidak diperiksa: cara manual yang pulang terlambat tetap layak dibandingkan."""
    patient = Settings(settings.vehicles, shift_seconds=10**9, capacities=settings.capacities)
    return follows_rules(manual, patient, orders)
