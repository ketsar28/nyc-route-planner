"""Membuat gambar sampul beranda dari data asli.

Sebaran 20 ribu titik jemput taksi digambar sebagai titik cahaya, sehingga bentuk
kota muncul dari datanya sendiri. Peta diputar agar Manhattan mendatar dan muat di
layar lebar. Rute di atasnya adalah hasil perencana untuk 50 titik dan 4 kendaraan.

    .venv/Scripts/python scripts/buat_gambar_sampul.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from planner.optimizer import Settings  # noqa: E402
from planner.places import ZONE_NAMES  # noqa: E402
from planner.predictor import DurationPredictor  # noqa: E402
from planner.service import plan_routes  # noqa: E402
from planner.stops import load_pool, sample_stops  # noqa: E402

WIDTH, HEIGHT = 1600, 854
CENTER = (40.7625, -73.9815)
KM_WIDE = 16.6
GRID_ANGLE = np.radians(29)  # kemiringan jalan Manhattan terhadap utara
DOT = np.array([247, 195, 37], dtype=float)
ROUTE_COLORS = ("#338ced", "#e76624", "#00a888", "#e24d8b")
STOPS, VEHICLES, SEED, HOUR, DAY = 50, 4, 42, 9, 1


def project(points: np.ndarray) -> np.ndarray:
    """[lat, lon] menjadi piksel, dengan arah uptown ke kanan."""
    north = (points[:, 0] - CENTER[0]) * 111.2
    east = (points[:, 1] - CENTER[1]) * 111.2 * np.cos(np.radians(CENTER[0]))
    uptown = north * np.cos(GRID_ANGLE) + east * np.sin(GRID_ANGLE)
    crosstown = east * np.cos(GRID_ANGLE) - north * np.sin(GRID_ANGLE)
    scale = WIDTH / KM_WIDE
    return np.column_stack([WIDTH / 2 + uptown * scale, HEIGHT * 0.70 + crosstown * scale])


def draw_dots(pool) -> Image.Image:
    spots = project(pool[["latitude", "longitude"]].to_numpy())
    grid, _, _ = np.histogram2d(
        spots[:, 1], spots[:, 0], bins=[HEIGHT // 2, WIDTH // 2], range=[[0, HEIGHT], [0, WIDTH]]
    )
    strength = np.clip(0.42 + 0.2 * grid, 0, 1) * (grid > 0)
    alpha = np.kron(strength, np.array([[1.0, 0.7], [0.7, 0.35]]))
    image = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    image[..., :3] = DOT
    image[..., 3] = (alpha * 255).astype(np.uint8)
    return Image.fromarray(image, "RGBA")


def draw_routes(routes: list[np.ndarray]) -> str:
    """SVG rute yang menggambar dirinya sendiri. Dipasang sebagai latar, jadi tanpa skrip."""
    paths = "".join(
        f'<path pathLength="1" stroke="{ROUTE_COLORS[i]}" style="animation-delay:{i * 0.5}s" '
        f'd="M{" L".join(f"{x:g} {y:g}" for x, y in route)}"/>'
        for i, route in enumerate(routes)
    )
    x, y = routes[0][0]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}"><style>'
        "path{fill:none;stroke-width:3.5;stroke-linejoin:round;stroke-linecap:round;"
        "stroke-dasharray:1;stroke-dashoffset:1;"
        "animation:g 5s cubic-bezier(.4,0,.3,1) forwards}"
        "@keyframes g{to{stroke-dashoffset:0}}"
        "@media(prefers-reduced-motion:reduce){path{animation:none;stroke-dashoffset:0}}"
        f'</style>{paths}<circle cx="{x:g}" cy="{y:g}" r="9" fill="#fff" stroke="#101216" '
        'stroke-width="4"/></svg>\n'
    )


def main() -> None:
    pool, predictor = load_pool(), DurationPredictor()
    draw_dots(pool).save(ROOT / "static" / "sampul.webp", quality=82, method=6)

    depot = ZONE_NAMES.index("Penn Station")
    settings = Settings(VEHICLES, service_seconds=300, search_seconds=10)
    stops = sample_stops(pool, STOPS, SEED)
    result = plan_routes(
        predictor, tuple(predictor.zone_centers[depot]), stops, HOUR, DAY, settings
    )
    pixels = project(result.points).round(1)
    routes = [pixels[route.nodes] for route in result.plan.routes]
    (ROOT / "static" / "sampul-rute.svg").write_text(draw_routes(routes), encoding="utf-8")
    cover = {
        "stops": STOPS,
        "vehicles": VEHICLES,
        "manual_finish_seconds": result.manual.finish_seconds,
        "finish_seconds": result.plan.finish_seconds,
        "manual_drive_seconds": result.manual.drive_seconds,
        "drive_seconds": result.plan.drive_seconds,
    }
    (ROOT / "artifacts" / "cover.json").write_text(json.dumps(cover) + "\n", encoding="utf-8")
    print(cover)


if __name__ == "__main__":
    main()
