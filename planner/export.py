"""Mengubah rencana menjadi tabel, CSV, dan tautan navigasi."""

import numpy as np
import pandas as pd

from planner.geo import distance_and_bearing
from planner.optimizer import DEPOT, Plan, Route

# Batas titik singgah pada tautan Google Maps, di luar titik awal dan akhir.
MAPS_WAYPOINTS = 9


def clock(start_minutes: int, seconds: float) -> str:
    """Jam dinding, misalnya 09.05, sekian detik setelah waktu berangkat."""
    minutes = (start_minutes + round(seconds / 60)) % (24 * 60)
    return f"{minutes // 60:02d}.{minutes % 60:02d}"


def duration_text(seconds: float) -> str:
    """Durasi yang mudah dibaca, misalnya "2 jam 5 menit"."""
    minutes = round(seconds / 60)
    hours, rest = divmod(minutes, 60)
    if hours and rest:
        return f"{hours} jam {rest} menit"
    return f"{hours} jam" if hours else f"{rest} menit"


def route_distance_km(route: Route, points: np.ndarray) -> float:
    """Jumlah jarak garis lurus sepanjang rute."""
    path = points[route.nodes]
    return float(distance_and_bearing(path[:-1], path[1:])[0].sum())


def itinerary(plan: Plan, stops: pd.DataFrame, depot_name: str, start_minutes: int) -> pd.DataFrame:
    """Jadwal lengkap: satu baris per persinggahan, termasuk kembali ke depot.

    Baris ke-n pada `stops` adalah node n+1, karena node 0 adalah depot.
    """
    rows = []
    for route in plan.routes:
        for order, visit in enumerate(route.visits, start=1):
            stop = stops.iloc[visit.node - 1]
            rows.append(
                {
                    "Kendaraan": route.vehicle + 1,
                    "Urutan": order,
                    "Titik": stop["name"],
                    "Tiba": clock(start_minutes, visit.arrival),
                    "Selesai": clock(start_minutes, visit.departure),
                    "Menit di jalan": round(visit.drive_seconds / 60),
                    "Latitude": round(float(stop["latitude"]), 6),
                    "Longitude": round(float(stop["longitude"]), 6),
                }
            )
        last_leg = route.drive_seconds - sum(visit.drive_seconds for visit in route.visits)
        back = clock(start_minutes, route.duration)
        rows.append(
            {
                "Kendaraan": route.vehicle + 1,
                "Urutan": len(route.visits) + 1,
                "Titik": f"Kembali ke {depot_name}",
                "Tiba": back,
                "Selesai": back,
                "Menit di jalan": round(last_leg / 60),
                "Latitude": None,
                "Longitude": None,
            }
        )
    return pd.DataFrame(rows)


def to_csv(table: pd.DataFrame) -> bytes:
    """CSV yang aman dibuka di Excel, termasuk bila nama titik diawali tanda rumus."""
    safe = table.copy()
    safe["Titik"] = [f"'{name}" if name[:1] in "=+-@" else name for name in safe["Titik"]]
    return safe.to_csv(index=False).encode("utf-8-sig")


def maps_links(route: Route, points: np.ndarray) -> list[str]:
    """Tautan Google Maps untuk satu rute, dipecah bila titiknya terlalu banyak."""
    nodes, links, start = route.nodes, [], DEPOT
    while start < len(nodes) - 1:
        part = nodes[start : start + MAPS_WAYPOINTS + 2]
        coords = [f"{points[node][0]:.6f},{points[node][1]:.6f}" for node in part]
        link = (
            "https://www.google.com/maps/dir/?api=1&travelmode=driving"
            f"&origin={coords[0]}&destination={coords[-1]}"
        )
        if len(coords) > 2:
            link += "&waypoints=" + "%7C".join(coords[1:-1])
        links.append(link)
        start += len(part) - 1
    return links
