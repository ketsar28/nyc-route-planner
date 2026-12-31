"""Prediksi durasi perjalanan dengan model XGBoost yang sudah dilatih."""

import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from planner.errors import PlannerError
from planner.geo import distance_and_bearing, in_service_area

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"

FEATURES = [
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "hour",
    "day",
    "distance_km",
    "grid_km",
    "along_avenue",
    "along_street",
    "bearing",
    "mid_latitude",
    "mid_longitude",
]

# Fitur digabung agar penjelasannya bisa dipahami orang.
FACTOR_GROUPS = {
    "Jarak": ["distance_km", "grid_km"],
    "Jam berangkat": ["hour"],
    "Hari": ["day"],
    "Lokasi jemput": ["pickup_longitude", "pickup_latitude"],
    "Lokasi tujuan": ["dropoff_longitude", "dropoff_latitude"],
    "Arah dan jalur": [
        "bearing",
        "along_avenue",
        "along_street",
        "mid_latitude",
        "mid_longitude",
    ],
}

# Dua titik sedekat ini dianggap tempat yang sama, jadi tidak ada perjalanan.
SAME_PLACE_KM = 0.02

# Jalan di Manhattan miring 29 derajat dari arah utara.
GRID_ANGLE = np.radians(29)
KM_PER_DEGREE = 111.2
NYC_LATITUDE = np.radians(40.75)


def trip_features(start, end, hour, day) -> tuple[np.ndarray, np.ndarray]:
    """Tabel fitur (urutan FEATURES) dan jarak lurus. Dipakai saat melatih dan memprediksi."""
    distance, bearing = distance_and_bearing(start, end)
    north = (end[:, 0] - start[:, 0]) * KM_PER_DEGREE
    east = (end[:, 1] - start[:, 1]) * KM_PER_DEGREE * np.cos(NYC_LATITUDE)
    avenue = east * np.sin(GRID_ANGLE) + north * np.cos(GRID_ANGLE)
    street = east * np.cos(GRID_ANGLE) - north * np.sin(GRID_ANGLE)
    middle = (start + end) / 2
    columns = [
        start[:, 1],
        start[:, 0],
        end[:, 1],
        end[:, 0],
        np.broadcast_to(hour, len(start)),
        np.broadcast_to(day, len(start)),
        distance,
        np.abs(avenue) + np.abs(street),  # jarak bila mengikuti blok jalan
        avenue,
        street,
        bearing,
        middle[:, 0],
        middle[:, 1],
    ]
    return np.column_stack(columns).astype(np.float32), distance


class DurationPredictor:
    """Membungkus model, zona, dan pembentukan fitur."""

    def __init__(self, artifacts: Path = ARTIFACTS) -> None:
        self._booster = xgb.Booster()
        self._booster.load_model(artifacts / "duration_model.ubj")
        raw = json.loads((artifacts / "zone_centers.json").read_text(encoding="utf-8"))
        self.zone_centers = np.array(raw["centers"], dtype=float)
        accuracy = json.loads((artifacts / "akurasi_model.json").read_text(encoding="utf-8"))
        self.accuracy: dict = accuracy
        # Jadwal menjumlahkan banyak ruas, jadi yang dipakai adalah waktu rata-rata.
        # Rata-rata lebih lama daripada waktu yang biasa, karena sesekali jalan macet.
        self._mean_ratio = float(accuracy["mean_ratio"])

    def predict(self, start, end, hour, day) -> np.ndarray:
        """Durasi (detik) untuk tiap pasang [lat, lon]. Jam dan hari boleh satu nilai."""
        start = np.atleast_2d(np.asarray(start, dtype=float))
        end = np.atleast_2d(np.asarray(end, dtype=float))
        features, distance = trip_features(start, end, hour, day)
        matrix = xgb.DMatrix(features, feature_names=FEATURES)
        seconds = np.expm1(self._booster.predict(matrix)).astype(float)
        return np.where(distance < SAME_PLACE_KM, 0.0, np.maximum(seconds, 0.0))

    def hourly_matrices(self, points, hour: int, day: int, count: int) -> np.ndarray:
        """Waktu tempuh rata-rata (detik) antara semua titik, satu matriks untuk setiap jam.

        Jam berikutnya boleh melewati tengah malam.
        """
        points = np.asarray(points, dtype=float)
        n = len(points)
        start, end = np.repeat(points, n, axis=0), np.tile(points, (n, 1))
        hours = np.repeat(np.arange(hour, hour + count), n * n)
        seconds = self.predict(
            np.tile(start, (count, 1)),
            np.tile(end, (count, 1)),
            hours % 24,
            (day + hours // 24) % 7,
        )
        result = np.rint(seconds * self._mean_ratio).astype(int).reshape(count, n, n)
        result[:, np.arange(n), np.arange(n)] = 0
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
        features, _ = trip_features(np.array([start], float), np.array([end], float), hour, day)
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

    def likely_range(self, seconds: float, distance_km: float) -> tuple[float, float]:
        """Rentang (detik) yang memuat 8 dari 10 perjalanan sejauh ini.

        Perjalanan pendek lebih sulit ditebak, jadi rentangnya lebih lebar.
        """
        spread = self.accuracy["range"]
        low, high = (np.interp(distance_km, spread["km"], spread[k]) for k in ("low", "high"))
        return float(seconds * low), float(seconds * high)


def check_trip(start, end, hour: int, day: int) -> None:
    """Memastikan masukan perjalanan masuk akal sebelum diprediksi."""
    for name, point in (("jemput", start), ("tujuan", end)):
        if not in_service_area(*point):
            raise PlannerError(f"Titik {name} berada di luar New York City.")
    if not 0 <= hour <= 23:
        raise PlannerError("Jam harus antara 0 dan 23.")
    if not 0 <= day <= 6:
        raise PlannerError("Hari harus antara 0 (Senin) dan 6 (Minggu).")
