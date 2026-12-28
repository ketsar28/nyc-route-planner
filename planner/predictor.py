"""Prediksi durasi perjalanan dengan model XGBoost yang sudah dilatih."""

import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from planner.errors import PlannerError
from planner.geo import distance_and_bearing, in_service_area

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"

FEATURES = [
    "vendor_id",
    "passenger_count",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "pickup_hour",
    "pickup_day_of_week",
    "distance_km",
    "bearing",
    "pickup_cluster",
    "dropoff_cluster",
    "route_cluster_encoded",
]

# Fitur digabung agar penjelasannya bisa dipahami orang.
FACTOR_GROUPS = {
    "Jarak": ["distance_km"],
    "Jam berangkat": ["pickup_hour"],
    "Hari": ["pickup_day_of_week"],
    "Lokasi jemput": ["pickup_longitude", "pickup_latitude", "pickup_cluster"],
    "Lokasi tujuan": ["dropoff_longitude", "dropoff_latitude", "dropoff_cluster"],
    "Arah dan jalur": ["bearing", "route_cluster_encoded"],
}

# RMSLE yang tercatat di riset/nyc_analysis.ipynb. Dipakai untuk rentang perkiraan.
LOG_ERROR = 0.31

# Dua titik sedekat ini dianggap tempat yang sama, jadi tidak ada perjalanan.
SAME_PLACE_KM = 0.02


def route_codes(zone_count: int) -> np.ndarray:
    """Tabel kode jalur [zona asal, zona tujuan] seperti saat model dilatih.

    Pelatihan memakai LabelEncoder atas teks "asal_tujuan", yang memberi nomor
    menurut urutan abjad. Kodenya bisa dihitung ulang tanpa menyimpan encoder.
    """
    labels = sorted(f"{a}_{b}" for a in range(zone_count) for b in range(zone_count))
    table = np.empty((zone_count, zone_count), dtype=int)
    for code, label in enumerate(labels):
        start, end = label.split("_")
        table[int(start), int(end)] = code
    return table


class DurationPredictor:
    """Membungkus model, zona, dan pembentukan fitur."""

    def __init__(self, artifacts: Path = ARTIFACTS) -> None:
        self._booster = xgb.Booster()
        self._booster.load_model(artifacts / "duration_model.ubj")
        raw = json.loads((artifacts / "zone_centers.json").read_text(encoding="utf-8"))
        self.zone_centers = np.array(raw["centers"], dtype=float)
        self._codes = route_codes(len(self.zone_centers))

    def zones(self, points: np.ndarray) -> np.ndarray:
        """Nomor zona terdekat untuk tiap titik."""
        gap = points[:, None, :] - self.zone_centers[None, :, :]
        return (gap**2).sum(axis=2).argmin(axis=1)

    def _features(self, start, end, hour, day) -> tuple[np.ndarray, np.ndarray]:
        distance, bearing = distance_and_bearing(start, end)
        start_zone, end_zone = self.zones(start), self.zones(end)
        ones = np.ones(len(start))
        columns = [
            ones,  # vendor_id
            ones,  # passenger_count
            start[:, 1],
            start[:, 0],
            end[:, 1],
            end[:, 0],
            np.broadcast_to(hour, len(start)),
            np.broadcast_to(day, len(start)),
            distance,
            bearing,
            start_zone,
            end_zone,
            self._codes[start_zone, end_zone],
        ]
        return np.column_stack(columns).astype(np.float32), distance

    def predict(self, start, end, hour, day) -> np.ndarray:
        """Durasi (detik) untuk tiap pasang [lat, lon]. Jam dan hari boleh satu nilai."""
        start = np.atleast_2d(np.asarray(start, dtype=float))
        end = np.atleast_2d(np.asarray(end, dtype=float))
        features, distance = self._features(start, end, hour, day)
        matrix = xgb.DMatrix(features, feature_names=FEATURES)
        seconds = np.expm1(self._booster.predict(matrix)).astype(float)
        return np.where(distance < SAME_PLACE_KM, 0.0, np.maximum(seconds, 0.0))

    def matrix(self, points, hour: int, day: int) -> np.ndarray:
        """Matriks waktu tempuh (detik, bilangan bulat) antara semua pasang titik."""
        points = np.asarray(points, dtype=float)
        n = len(points)
        seconds = self.predict(np.repeat(points, n, axis=0), np.tile(points, (n, 1)), hour, day)
        result = np.rint(seconds).astype(int).reshape(n, n)
        np.fill_diagonal(result, 0)
        return result

    def hourly_profile(self, start, end, day: int) -> np.ndarray:
        """Durasi (detik) bila berangkat pada tiap jam, 0 sampai 23."""
        return self.predict(np.tile(start, (24, 1)), np.tile(end, (24, 1)), np.arange(24), day)

    def explain(self, start, end, hour: int, day: int) -> dict[str, float]:
        """Pengaruh tiap faktor, dalam persen terhadap perjalanan rata-rata.

        Nilai +25 berarti faktor itu membuat perjalanan 25% lebih lama. Dihitung
        dari nilai SHAP bawaan XGBoost. Karena model bekerja pada skala logaritma,
        pengaruhnya saling dikalikan, bukan dijumlahkan.
        """
        features, _ = self._features(np.array([start], float), np.array([end], float), hour, day)
        matrix = xgb.DMatrix(features, feature_names=FEATURES)
        shap = self._booster.predict(matrix, pred_contribs=True)[0]
        by_feature = dict(zip(FEATURES, shap[:-1], strict=True))
        return {
            group: float(np.expm1(sum(by_feature[name] for name in names)) * 100)
            for group, names in FACTOR_GROUPS.items()
        }

    def importance(self) -> dict[str, float]:
        """Porsi peran tiap faktor di seluruh model, berjumlah 100."""
        gain = self._booster.get_score(importance_type="total_gain")
        groups = {g: sum(gain.get(n, 0.0) for n in names) for g, names in FACTOR_GROUPS.items()}
        total = sum(groups.values())
        return {group: 100 * value / total for group, value in groups.items()}


def likely_range(seconds: float) -> tuple[float, float]:
    """Rentang perkiraan (detik), sekitar satu simpangan galat ke bawah dan ke atas."""
    factor = float(np.exp(LOG_ERROR))
    return seconds / factor, seconds * factor


def check_trip(start, end, hour: int, day: int) -> None:
    """Memastikan masukan perjalanan masuk akal sebelum diprediksi."""
    for name, point in (("jemput", start), ("tujuan", end)):
        if not in_service_area(*point):
            raise PlannerError(f"Titik {name} berada di luar New York City.")
    if not 0 <= hour <= 23:
        raise PlannerError("Jam harus antara 0 dan 23.")
    if not 0 <= day <= 6:
        raise PlannerError("Hari harus antara 0 (Senin) dan 6 (Minggu).")
