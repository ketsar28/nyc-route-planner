"""Grafik Altair. Warna mengikuti tema di .streamlit/config.toml."""

import altair as alt
import numpy as np
import pandas as pd

from planner.export import clock
from planner.optimizer import Plan
from ui.peta import VEHICLE_COLORS

FASTER, SLOWER = "#2f86dd", "#e2662a"
NEUTRAL = "#8b919b"
TAXI = "#e0a800"


def hourly_chart(seconds: np.ndarray, selected: int) -> alt.Chart:
    """Durasi menurut jam berangkat, dengan jam yang dipilih ditonjolkan."""
    table = pd.DataFrame(
        {
            "Jam": [f"{hour:02d}" for hour in range(24)],
            "Menit": seconds / 60,
            "Berangkat": [f"{hour:02d}.00" for hour in range(24)],
            "Dipilih": [hour == selected for hour in range(24)],
        }
    )
    return (
        alt.Chart(table)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Jam:N", title="Jam berangkat", axis=alt.Axis(labelAngle=0, labelOverlap=True)),
            y=alt.Y("Menit:Q", title="Menit", axis=alt.Axis(tickCount=4)),
            color=alt.Color(
                "Dipilih:N",
                legend=None,
                scale=alt.Scale(domain=[False, True], range=[NEUTRAL, TAXI]),
            ),
            tooltip=["Berangkat", alt.Tooltip("Menit:Q", format=".0f", title="Durasi (menit)")],
        )
        .properties(height=230)
    )


def factor_chart(factors: dict[str, float]) -> alt.Chart:
    """Faktor yang memperlambat ke kanan, yang mempercepat ke kiri."""
    table = pd.DataFrame({"Faktor": list(factors), "Pengaruh": list(factors.values())})
    table["Arah"] = np.where(table["Pengaruh"] >= 0, "Lebih lama", "Lebih cepat")
    table["Teks"] = [f"{value:+.0f}%" for value in table["Pengaruh"]]
    order = table.reindex(table["Pengaruh"].abs().sort_values(ascending=False).index)["Faktor"]
    low, high = min(table["Pengaruh"].min(), 0), max(table["Pengaruh"].max(), 0)
    room = (high - low) * 0.16 or 1
    base = alt.Chart(table).encode(
        y=alt.Y("Faktor:N", sort=order.tolist(), title=None, axis=alt.Axis(labelLimit=160)),
        x=alt.X(
            "Pengaruh:Q",
            title="Pengaruh terhadap durasi (%)",
            scale=alt.Scale(domain=[low - room, high + room], nice=False),
            axis=alt.Axis(tickCount=5),
        ),
        tooltip=["Faktor", alt.Tooltip("Teks", title="Pengaruh"), "Arah"],
    )
    bars = base.mark_bar(size=18, cornerRadiusEnd=4).encode(
        color=alt.Color(
            "Arah:N",
            title=None,
            scale=alt.Scale(domain=["Lebih cepat", "Lebih lama"], range=[FASTER, SLOWER]),
            legend=alt.Legend(orient="top"),
        )
    )
    slower = base.transform_filter("datum.Pengaruh >= 0").mark_text(align="left", dx=6)
    faster = base.transform_filter("datum.Pengaruh < 0").mark_text(align="right", dx=-6)
    return alt.layer(bars, slower.encode(text="Teks:N"), faster.encode(text="Teks:N")).properties(
        height=250
    )


def importance_chart(importance: dict[str, float]) -> alt.Chart:
    """Porsi peran tiap faktor di seluruh model."""
    table = pd.DataFrame({"Faktor": list(importance), "Porsi": list(importance.values())})
    base = alt.Chart(table).encode(
        y=alt.Y("Faktor:N", sort="-x", title=None, axis=alt.Axis(labelLimit=160)),
        x=alt.X("Porsi:Q", title="Porsi peran (%)", scale=alt.Scale(domainMax=65)),
        tooltip=["Faktor", alt.Tooltip("Porsi:Q", format=".1f", title="Porsi (%)")],
    )
    bars = base.mark_bar(size=18, cornerRadiusEnd=4, color=TAXI)
    return bars + base.mark_text(align="left", dx=6).encode(text=alt.Text("Porsi:Q", format=".0f"))


def fleet_chart(plan: Plan, names: list[str], start_minutes: int, dark: bool) -> alt.Chart:
    """Linimasa armada: batang adalah waktu di jalan, celahnya waktu bongkar."""
    rows = []
    for route in plan.routes:
        label, previous, origin = f"Kendaraan {route.vehicle + 1}", 0, "Depot"
        for visit in route.visits:
            name = names[visit.node - 1]
            rows.append((label, previous, visit.arrival, origin, name))
            previous, origin = visit.departure, name
        rows.append((label, previous, route.duration, origin, "Depot"))
    table = pd.DataFrame(rows, columns=["Kendaraan", "Mulai", "Sampai", "Dari", "Ke"])
    table["Berangkat"] = [clock(start_minutes, value) for value in table["Mulai"]]
    table["Tiba"] = [clock(start_minutes, value) for value in table["Sampai"]]
    # Waktu dinding, supaya sumbunya terbaca sebagai jam.
    day = pd.Timestamp("2016-01-01") + pd.Timedelta(minutes=start_minutes)
    table["Mulai"] = day + pd.to_timedelta(table["Mulai"], unit="s")
    table["Sampai"] = day + pd.to_timedelta(table["Sampai"], unit="s")

    colors = VEHICLE_COLORS["dark" if dark else "light"]
    vehicles = [f"Kendaraan {route.vehicle + 1}" for route in plan.routes]
    palette = [colors[route.vehicle % len(colors)] for route in plan.routes]
    return (
        alt.Chart(table)
        .mark_bar(size=20, cornerRadius=3)
        .encode(
            y=alt.Y("Kendaraan:N", sort=vehicles, title=None),
            x=alt.X("Mulai:T", title=None, axis=alt.Axis(format="%H.%M", tickCount=6)),
            x2="Sampai:T",
            color=alt.Color(
                "Kendaraan:N", legend=None, scale=alt.Scale(domain=vehicles, range=palette)
            ),
            tooltip=["Kendaraan", "Dari", "Ke", "Berangkat", "Tiba"],
        )
        .properties(height=max(110, 38 * len(vehicles) + 40))
    )
