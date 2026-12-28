"""Alur lengkap dari titik menjadi rencana. Dipakai aplikasi web dan REST API."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from planner.errors import PlannerError
from planner.geo import in_service_area
from planner.optimizer import Plan, Settings, manual_plan, optimize
from planner.predictor import DurationPredictor


@dataclass
class RoutePlan:
    """Hasil optimisasi beserta pembandingnya."""

    plan: Plan
    manual: Plan
    points: np.ndarray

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

    @property
    def comparable(self) -> bool:
        """Perbandingan hanya adil bila semua titik terlayani."""
        return not self.plan.skipped


def plan_routes(
    predictor: DurationPredictor,
    depot: tuple[float, float],
    stops: pd.DataFrame,
    hour: int,
    day: int,
    settings: Settings,
) -> RoutePlan:
    """Menyusun rute untuk satu depot dan daftar titik (kolom latitude, longitude)."""
    if not in_service_area(*depot):
        raise PlannerError("Depot berada di luar New York City.")
    points = np.vstack([depot, stops[["latitude", "longitude"]].to_numpy(dtype=float)])
    matrix = predictor.matrix(points, hour, day)
    manual = manual_plan(matrix, points, settings)
    start = manual if settings.goal == "seimbang" else None
    return RoutePlan(optimize(matrix, settings, start), manual, points)
