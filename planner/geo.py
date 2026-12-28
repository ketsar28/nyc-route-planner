"""Perhitungan jarak, arah, dan batas wilayah."""

import numpy as np

EARTH_RADIUS_KM = 6371.0

# Wilayah yang masuk akal untuk model: lima borough dan bandara di sekitarnya.
LAT_MIN, LAT_MAX = 40.49, 40.92
LON_MIN, LON_MAX = -74.27, -73.68


def in_service_area(lat, lon):
    """True bila koordinat berada di wilayah New York City. Menerima angka atau array."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    inside = (lat >= LAT_MIN) & (lat <= LAT_MAX) & (lon >= LON_MIN) & (lon <= LON_MAX)
    return bool(inside) if inside.ndim == 0 else inside


def distance_and_bearing(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Jarak garis lurus (km) dan arah (derajat) untuk tiap pasang [lat, lon]."""
    lat1, lon1 = np.radians(start[:, 0]), np.radians(start[:, 1])
    lat2, lon2 = np.radians(end[:, 0]), np.radians(end[:, 1])
    dlat, dlon = lat2 - lat1, lon2 - lon1

    chord = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    distance = EARTH_RADIUS_KM * 2 * np.arcsin(np.sqrt(np.clip(chord, 0, 1)))

    y = np.sin(dlon) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return distance, np.degrees(np.arctan2(y, x))


def distance_matrix(points: np.ndarray) -> np.ndarray:
    """Jarak garis lurus (km) antara semua pasang titik."""
    n = len(points)
    distance, _ = distance_and_bearing(np.repeat(points, n, axis=0), np.tile(points, (n, 1)))
    return distance.reshape(n, n)
