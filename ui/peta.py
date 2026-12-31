"""Komponen peta interaktif berbasis MapLibre."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from planner.export import clock
from planner.optimizer import DEPOT, Plan

FOLDER = Path(__file__).parent / "komponen"
STATIC = Path(__file__).parent.parent / "static"

# Urutan warna kendaraan tetap.
VEHICLE_COLORS = {
    "light": [
        "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
    ],
    "dark": [
        "#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263",
    ],
}  # fmt: skip


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


_MAP = st.components.v2.component(
    "peta_rute",
    html="""<div class="peta">
  <div class="kanvas"></div>
  <div class="kendali" hidden></div>
  <div class="linimasa" hidden>
    <div class="nama"></div><div class="waktu"><div class="jalur"></div></div>
  </div>
</div>""",
    css=_read(STATIC / "maplibre-gl.css") + "\n" + _read(FOLDER / "peta.css"),
    js=_read(FOLDER / "peta.js"),
)


def trip_map(
    start: tuple[float, float],
    end: tuple[float, float],
    active: str,
    on_pick: Callable[[], None],
    key: str,
) -> None:
    """Peta dengan dua penanda yang bisa digeser atau dipindah dengan klik."""
    _MAP(
        key=key,
        data={"mode": "trip", "start": list(start), "end": list(end), "active": active},
        on_picked_change=on_pick,
    )


def route_map(
    plan: Plan,
    points: np.ndarray,
    stops: pd.DataFrame,
    depot_name: str,
    start_minutes: int,
    follow_roads: bool,
    key: str,
) -> None:
    """Peta rute seluruh armada dengan pemutar perjalanan dan linimasa."""
    routes = []
    for route in plan.routes:
        visits = [
            {
                "name": str(stops.iloc[visit.node - 1]["name"]),
                "at": points[visit.node].tolist(),
                "arrival": visit.arrival,
                "departure": visit.departure,
                "clock": clock(start_minutes, visit.arrival),
            }
            for visit in route.visits
        ]
        routes.append({"vehicle": route.vehicle, "duration": route.duration, "visits": visits})
    skipped = [
        {"name": str(stops.iloc[node - 1]["name"]), "at": points[node].tolist()}
        for node in plan.skipped
    ]
    _MAP(
        key=key,
        data={
            "mode": "routes",
            "colors": VEHICLE_COLORS,
            "depot": {"name": depot_name, "at": points[DEPOT].tolist()},
            "routes": routes,
            "skipped": skipped,
            "startMinutes": start_minutes,
            "finish": plan.finish_seconds,
            "followRoads": follow_roads,
        },
    )
