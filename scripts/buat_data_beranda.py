"""Menyiapkan data untuk animasi di Beranda dan Cara kerja.

Hasilnya disimpan di static/ dan dimuat langsung oleh peramban:

- kota.bin       titik jemput taksi, disusun menjadi menara menurut kepadatannya
- beranda.json   rute cara manual dan rute perencana untuk beberapa ukuran armada
- pencarian.json rekaman pencarian rute, dari susunan awal sampai yang terbaik
- sampul.webp    gambar pengganti untuk peramban tanpa WebGL

Bentuk jalan diambil dari layanan publik OSRM, jadi butuh koneksi internet.

    .venv/Scripts/python scripts/buat_data_beranda.py
"""

import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from planner.optimizer import (  # noqa: E402
    Plan,
    Route,
    Settings,
    build_route,
    manual_plan,
    optimize,
    retime,
)
from planner.places import ZONE_NAMES  # noqa: E402
from planner.predictor import DurationPredictor  # noqa: E402
from planner.service import average_hours  # noqa: E402
from planner.stops import load_pool, sample_stops  # noqa: E402

STATIC = ROOT / "static"
STOPS, SEED, HOUR, DAY, DEPOT = 50, 42, 9, 1, "Penn Station"
FLEETS = (2, 4, 6)
SERVICE_SECONDS, SEARCH_SECONDS, SHIFT_HOURS = 300, 10, 8
CENTER = (40.7549, -73.9760)  # titik nol peta, dalam meter ke timur dan ke utara
CELL = 130  # lebar satu menara, meter
FLOOR = 34  # tinggi satu tingkat, meter
ROADS = "https://router.project-osrm.org/route/v1/driving/"


def to_meters(points: np.ndarray) -> np.ndarray:
    north = (points[:, 0] - CENTER[0]) * 111_200
    east = (points[:, 1] - CENTER[1]) * 111_200 * np.cos(np.radians(CENTER[0]))
    return np.column_stack([east, north])


def city_towers(spots: np.ndarray) -> np.ndarray:
    """Titik di petak yang sama ditumpuk, sehingga daerah ramai menjadi menara."""
    cells = np.floor(spots / CELL).astype(int)
    order = np.lexsort((cells[:, 1], cells[:, 0]))
    cells, spots = cells[order], spots[order]
    new_cell = np.r_[True, (np.diff(cells, axis=0) != 0).any(axis=1)]
    first = np.maximum.accumulate(np.where(new_cell, np.arange(len(cells)), 0))
    level = np.arange(len(cells)) - first
    towers = np.column_stack([spots, level * FLOOR])
    return np.clip(np.rint(towers), -32767, 32767).astype("<i2")


def simplify(path: np.ndarray, tolerance: float = 12) -> np.ndarray:
    """Membuang belokan yang simpangannya di bawah toleransi (Douglas-Peucker)."""
    keep, stack = {0, len(path) - 1}, [(0, len(path) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        line, offset = path[b] - path[a], path[a + 1 : b] - path[a]
        length = np.hypot(*line)
        gap = (
            np.abs(line[0] * offset[:, 1] - line[1] * offset[:, 0]) / length
            if length
            else np.hypot(offset[:, 0], offset[:, 1])
        )
        far = int(gap.argmax())
        if gap[far] > tolerance:
            keep.add(a + 1 + far)
            stack += [(a, a + 1 + far), (a + 1 + far, b)]
    return path[sorted(keep)]


def road_legs(stops: np.ndarray) -> list[np.ndarray]:
    """Bentuk jalan per ruas. Garis lurus bila layanannya tidak menjawab."""
    path = ";".join(f"{lon:.5f},{lat:.5f}" for lat, lon in stops)
    address = f"{ROADS}{path}?overview=false&steps=true&geometries=geojson"
    try:
        with urllib.request.urlopen(address, timeout=30) as reply:
            legs = json.load(reply)["routes"][0]["legs"]
    except OSError as error:
        print("Garis lurus dipakai:", error)
        return [to_meters(stops[i : i + 2]) for i in range(len(stops) - 1)]
    finally:
        time.sleep(1.1)  # layanan gratis, paling banyak satu permintaan per detik
    result = []
    for leg in legs:
        points = [point for step in leg["steps"] for point in step["geometry"]["coordinates"]]
        result.append(simplify(to_meters(np.array(points)[:, ::-1])))
    return result


def describe(plan: Plan, points: np.ndarray) -> dict:
    """Jadwal dan jalur tiap kendaraan. Waktu dalam detik sejak berangkat."""
    routes = []
    for route in plan.routes:
        legs, clock = [], 0
        ends = [(visit.arrival, visit.departure) for visit in route.visits]
        ends.append((route.duration, route.duration))
        for path, (arrival, departure) in zip(road_legs(points[route.nodes]), ends, strict=True):
            legs.append({"dari": clock, "sampai": arrival, "jalur": path.round().astype(int)})
            clock = departure
        routes.append(
            {
                "kendaraan": route.vehicle,
                "titik": [visit.node - 1 for visit in route.visits],
                "selesai": route.duration,
                "ruas": [{**leg, "jalur": leg["jalur"].ravel().tolist()} for leg in legs],
            }
        )
    return {"selesai": plan.finish_seconds, "di_jalan": plan.drive_seconds, "rute": routes}


def record_search(
    average: np.ndarray, hourly: np.ndarray, manual: Plan, settings: Settings
) -> list[dict]:
    """Setiap susunan yang lebih cepat selesai daripada sebelumnya."""
    frames = []

    def add(orders: list[list[int]]) -> None:
        routes: list[Route] = [
            build_route(vehicle, nodes, hourly, settings.service_seconds)
            for vehicle, nodes in enumerate(orders)
        ]
        plan = Plan(routes, [])
        if not frames or plan.finish_seconds < frames[-1]["selesai"]:
            frames.append(
                {
                    "selesai": plan.finish_seconds,
                    "rute": [[node - 1 for node in nodes] for nodes in orders],
                }
            )

    add([route.nodes[1:-1] for route in manual.routes])
    optimize(average, settings, manual, add)
    return frames


def fallback_image(spots: np.ndarray) -> Image.Image:
    """Sebaran titik yang sama, dilihat dari atas dengan Manhattan mendatar."""
    width, height, angle = 1600, 900, np.radians(29)
    uptown = spots[:, 1] * np.cos(angle) + spots[:, 0] * np.sin(angle)
    crosstown = spots[:, 0] * np.cos(angle) - spots[:, 1] * np.sin(angle)
    scale = width / 16_600
    grid, _, _ = np.histogram2d(
        height * 0.68 + crosstown * scale,
        width / 2 + uptown * scale,
        bins=[height // 2, width // 2],
        range=[[0, height], [0, width]],
    )
    strength = np.kron(np.clip(0.4 + 0.2 * grid, 0, 1) * (grid > 0), [[1.0, 0.7], [0.7, 0.35]])
    ground, light = np.array([11, 13, 17]), np.array([247, 195, 37])
    pixels = ground + strength[..., None] * (light - ground)
    return Image.fromarray(pixels.astype(np.uint8), "RGB")


def write_json(name: str, content: dict) -> None:
    (STATIC / name).write_text(json.dumps(content, separators=(",", ":")) + "\n", encoding="utf-8")


def main() -> None:
    pool, predictor = load_pool(), DurationPredictor()
    spots = to_meters(pool[["latitude", "longitude"]].to_numpy())
    (STATIC / "kota.bin").write_bytes(city_towers(spots).tobytes())
    fallback_image(spots).save(STATIC / "sampul.webp", quality=80, method=6)

    stops = sample_stops(pool, STOPS, SEED)[["latitude", "longitude"]].to_numpy()
    points = np.vstack([predictor.zone_centers[ZONE_NAMES.index(DEPOT)], stops])
    hourly = predictor.hourly_matrices(points, HOUR, DAY, SHIFT_HOURS)
    meters = to_meters(points).round().astype(int).tolist()

    fleets = {}
    for vehicles in FLEETS:
        settings = Settings(
            vehicles, service_seconds=SERVICE_SECONDS, search_seconds=SEARCH_SECONDS
        )
        manual = manual_plan(hourly, points, settings)
        average = average_hours(hourly, manual.finish_seconds)
        best = retime(optimize(average, settings, manual), hourly, settings)
        fleets[vehicles] = {
            "manual": describe(manual, points),
            "perencana": describe(best, points),
        }
        print(vehicles, "kendaraan:", manual.finish_seconds, "->", best.finish_seconds, "detik")
        if vehicles == 4:
            frames = record_search(average, hourly, manual, settings)
            print(len(frames), "langkah pencarian terekam")

    base = {"depot": meters[0], "titik": meters[1:]}
    write_json("beranda.json", {**base, "jam": HOUR, "armada": fleets})
    write_json("pencarian.json", {**base, "langkah": frames})


if __name__ == "__main__":
    main()
