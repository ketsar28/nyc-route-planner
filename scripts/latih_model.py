"""Melatih ulang model durasi dan mengukur akurasinya pada perjalanan yang belum pernah dilihat.

Data: train.csv dari lomba Kaggle "NYC Taxi Trip Duration" (tidak disimpan di repo).

    python scripts/latih_model.py lokasi/train.csv

Hasilnya artifacts/duration_model.ubj dan artifacts/akurasi_model.json. Setelah itu
jalankan pytest dan scripts/buat_data_beranda.py.
"""

import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from planner.geo import in_service_area
from planner.predictor import ARTIFACTS, FEATURES, SAME_PLACE_KM, trip_features

ROUNDS = 500
SEED = 7
STORM_DAYS = (23, 24, 25)  # badai salju 23 sampai 25 Januari 2016
RANGE_BINS = (0.02, 0.5, 1, 2, 4, 8, 15, 40)  # km
SETTINGS = {
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "eta": 0.12,
    "max_depth": 0,
    "grow_policy": "lossguide",
    "max_leaves": 128,
    "min_child_weight": 40,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "reg_lambda": 2,
    # Tempat yang lebih jauh tidak boleh diprediksi lebih cepat hanya karena jaraknya.
    "monotone_constraints": {"distance_km": 1, "grid_km": 1},
    "nthread": 6,
    "seed": 1,
}


def load(path: Path) -> pd.DataFrame:
    read = pd.read_parquet if path.suffix == ".parquet" else pd.read_csv
    trips = read(path)
    inside = in_service_area(trips["pickup_latitude"], trips["pickup_longitude"])
    inside &= in_service_area(trips["dropoff_latitude"], trips["dropoff_longitude"])
    return trips[inside & trips["trip_duration"].between(60, 3 * 3600)].reset_index(drop=True)


def scores(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    gap = predicted - actual
    log_gap = np.log1p(predicted) - np.log1p(actual)
    return {
        "rmsle": round(float(np.sqrt((log_gap**2).mean())), 4),
        "mae_minutes": round(float(np.abs(gap).mean() / 60), 2),
        "median_error_minutes": round(float(np.median(np.abs(gap)) / 60), 2),
        "r2": round(float(1 - (gap**2).sum() / ((actual - actual.mean()) ** 2).sum()), 3),
    }


def main(path: Path) -> None:
    trips = load(path)
    start = trips[["pickup_latitude", "pickup_longitude"]].to_numpy()
    end = trips[["dropoff_latitude", "dropoff_longitude"]].to_numpy()
    time = pd.to_datetime(trips["pickup_datetime"])
    features, km = trip_features(
        start, end, time.dt.hour.to_numpy(), time.dt.day_of_week.to_numpy()
    )
    seconds = trips["trip_duration"].to_numpy(float)
    speed = km / (seconds / 3600)

    # Kecepatan mustahil berarti argo lupa dimatikan atau posisi GPS yang salah.
    usable = (km >= SAME_PLACE_KM) & (speed > 0.5) & (speed < 110)
    normal = usable & ~time.dt.day_of_year.isin(STORM_DAYS).to_numpy()
    draw = np.random.default_rng(SEED).random(len(trips))
    test, tuning = usable & (draw < 0.15), normal & (draw >= 0.15) & (draw < 0.2)
    train = normal & (draw >= 0.2)

    def table(rows):
        return xgb.QuantileDMatrix(features[rows], np.log1p(seconds[rows]), feature_names=FEATURES)

    data = table(train)
    model = xgb.train(SETTINGS, data, ROUNDS, evals=[(data, "latih")], verbose_eval=100)
    model.save_model(ARTIFACTS / "duration_model.ubj")

    def predict(rows):
        return np.expm1(model.predict(xgb.DMatrix(features[rows], feature_names=FEATURES))).astype(
            float
        )

    # Koreksi rata-rata dan rentang diambil dari data penyetelan, lalu diperiksa di data uji.
    guess, actual, distance = predict(tuning), seconds[tuning], km[tuning]
    mean_ratio = actual.sum() / guess.sum()
    spread = {"km": [], "low": [], "high": []}
    for near, far in pairwise(RANGE_BINS):
        rows = (distance >= near) & (distance < far)
        low, high = np.quantile(actual[rows] / guess[rows], [0.1, 0.9])
        for key, value in zip(spread, (np.median(distance[rows]), low, high), strict=True):
            spread[key].append(round(float(value), 3))

    guess, actual, distance = predict(test), seconds[test], km[test]
    low, high = (np.interp(distance, spread["km"], spread[key]) for key in ("low", "high"))
    result = {
        "train_trips": int(train.sum()),
        "test_trips": int(test.sum()),
        **scores(actual, guess),
        "total_ratio": round(float(guess.sum() * mean_ratio / actual.sum()), 3),
        "inside_range": round(
            float(((actual >= guess * low) & (actual <= guess * high)).mean()), 3
        ),
        "mean_ratio": round(float(mean_ratio), 3),
        "range": spread,
    }
    (ARTIFACTS / "akurasi_model.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
