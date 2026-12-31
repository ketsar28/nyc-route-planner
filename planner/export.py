"""Mengubah rencana menjadi tabel, CSV, Excel, biaya, dan tautan navigasi."""

import io

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font

from planner.geo import distance_and_bearing
from planner.optimizer import DEPOT, Plan, Route

# Batas titik singgah pada tautan Google Maps, di luar titik awal dan akhir.
MAPS_WAYPOINTS = 9

# Jalan di New York rata-rata 1,5 kali lebih panjang daripada garis lurusnya. Diukur dari
# 324 ruas rute contoh yang bentuk jalannya diambil dari OSRM.
ROAD_RATIO = 1.5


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


def plan_cost(plan: Plan, points: np.ndarray, per_hour: float, per_km: float) -> float:
    """Perkiraan biaya: upah selama kendaraan bertugas ditambah biaya per km jalan."""
    hours = sum(route.duration for route in plan.routes) / 3600
    km = sum(route_distance_km(route, points) for route in plan.routes) * ROAD_RATIO
    return hours * per_hour + km * per_km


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
                    "Menit menunggu": round(visit.wait_seconds / 60),
                    "Muatan": _load(stop),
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
                "Menit menunggu": 0,
                "Muatan": None,
                "Latitude": None,
                "Longitude": None,
            }
        )
    return pd.DataFrame(rows)


def _load(stop: pd.Series) -> int | None:
    """Muatan titik. Kosong dihitung satu, dan None bila daftarnya tidak memakai muatan."""
    if "load" not in stop:
        return None
    return 1 if pd.isna(stop["load"]) else int(stop["load"])


def _compact(table: pd.DataFrame) -> pd.DataFrame:
    """Tanpa kolom muatan dan menunggu bila rencananya tidak memakainya."""
    unused = [name for name in ("Muatan",) if table[name].isna().all()]
    unused += [name for name in ("Menit menunggu",) if not table[name].any()]
    return table.drop(columns=unused)


def to_csv(table: pd.DataFrame) -> bytes:
    """CSV yang aman dibuka di Excel, termasuk bila nama titik diawali tanda rumus."""
    safe = _compact(table).copy()
    safe["Titik"] = [f"'{name}" if name[:1] in "=+-@" else name for name in safe["Titik"]]
    return safe.to_csv(index=False).encode("utf-8-sig")


def to_excel(table: pd.DataFrame) -> bytes:
    """Buku kerja Excel dengan satu lembar untuk setiap kendaraan."""
    book = Workbook()
    book.remove(book.active)
    for vehicle, rows in _compact(table).groupby("Kendaraan", sort=True):
        sheet = book.create_sheet(f"Kendaraan {vehicle}")
        rows = rows.drop(columns="Kendaraan").astype(object)
        sheet.append(list(rows.columns))
        for row in rows.where(rows.notna(), None).itertuples(index=False):
            sheet.append(list(row))
        for cells in sheet.iter_rows():
            for cell in cells:
                if cell.data_type == "f":  # nama berawalan "=" tetap teks, bukan rumus
                    cell.data_type = "s"
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        for column in sheet.columns:
            width = max(len(str(cell.value or "")) for cell in column)
            sheet.column_dimensions[column[0].column_letter].width = min(width + 2, 50)
        sheet.freeze_panes = "A2"
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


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
