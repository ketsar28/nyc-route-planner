import numpy as np
import streamlit as st

from planner.errors import PlannerError
from planner.export import duration_text
from planner.geo import distance_and_bearing
from planner.places import DAY_NAMES, PLACES
from planner.predictor import check_trip
from ui.alamat import address_box
from ui.data import predictor
from ui.grafik import big_number, factor_chart, hourly_chart
from ui.penjaga import picked_point
from ui.peta import trip_map
from ui.tata_letak import page_header

ON_MAP = "Titik di peta"
OPTIONS = [*PLACES, ON_MAP]
ENDS = {"start": "Jemput", "end": "Tujuan"}

state = st.session_state
state.setdefault("start_point", PLACES["Times Square"])
state.setdefault("end_point", PLACES["Bandara JFK"])


def set_from_map() -> None:
    """Klik atau geser penanda di peta memindahkan titik jemput atau tujuan."""
    picked = state.trip_map.picked
    if isinstance(picked, dict) and picked.get("which") in ENDS:
        move_point(picked["which"], picked)


def set_from_address() -> None:
    move_point(state.active_end, state.trip_address.picked)


def move_point(which: str, picked: dict) -> None:
    point = picked_point(picked)
    if point is None:
        return
    state[f"{which}_point"] = point
    state[which] = ON_MAP
    state.active_end = "end" if which == "start" else "start"


def set_hour() -> None:
    if state.hours.jam in range(24):
        state.trip_hour = int(state.hours.jam)


def swap() -> None:
    state.start, state.end = state.end, state.start
    state.start_point, state.end_point = state.end_point, state.start_point


def resolve(which: str) -> tuple[float, float]:
    """Koordinat titik. Pilihan dari daftar juga disimpan sebagai titik terakhir di peta."""
    if state[which] != ON_MAP:
        state[f"{which}_point"] = PLACES[state[which]]
    return state[f"{which}_point"]


page_header(
    "Berapa lama perjalanannya?",
    "Pilih dua tempat di New York City, lalu lihat perkiraan durasinya pada tiap jam.",
)

controls, canvas = st.columns([2, 3], gap="large")

with controls:
    st.selectbox(
        "Jemput di", OPTIONS, OPTIONS.index("Times Square"), key="start", bind="query-params"
    )
    st.selectbox("Tujuan", OPTIONS, OPTIONS.index("Bandara JFK"), key="end", bind="query-params")
    st.button("Tukar jemput dan tujuan", on_click=swap)
    day = st.selectbox(
        "Hari", DAY_NAMES, DAY_NAMES.index("Senin"), key="trip_day", bind="query-params"
    )
    hour = st.slider(
        "Jam berangkat", 0, 23, 17, format="%02d.00", key="trip_hour", bind="query-params"
    )

start, end = resolve("start"), resolve("end")
day_index = DAY_NAMES.index(day)

with canvas:
    active = st.segmented_control(
        "Pilih titik, lalu tentukan tempatnya di peta",
        list(ENDS),
        default="end",
        required=True,
        format_func=ENDS.get,
        key="active_end",
    )
    address_box(f"Atau cari alamat {ENDS[active].lower()}", set_from_address, key="trip_address")
    trip_map(start, end, active, set_from_map, key="trip_map")

try:
    check_trip(start, end, hour, day_index)
except PlannerError as error:
    st.error(str(error))
    st.stop()

hourly = predictor().hourly_profile(start, end, day_index)
seconds = float(hourly[hour])
if seconds == 0:
    st.info("Titik jemput dan tujuan berada di tempat yang sama. Pindahkan salah satunya.")
    st.stop()

distance = float(distance_and_bearing(np.array([start]), np.array([end]))[0][0])
distance_text = f"{distance:.1f}".replace(".", ",")
low, high = predictor().likely_range(seconds, distance)
fastest, slowest = int(hourly.argmin()), int(hourly.argmax())

with controls:
    big_number(
        duration_text(seconds),
        f"8 dari 10 perjalanan sejauh ini memakan {duration_text(low)} sampai "
        f"{duration_text(high)}. "
        f"Jarak garis lurus {distance_text} km.",
        key="result",
    )

st.space("small")
with st.container(key="tata_grafik"):
    by_hour, by_factor = st.columns(2, gap="large")
with by_hour:
    st.subheader(f"Berangkat pukul {fastest:02d}.00 paling cepat", anchor=False)
    st.caption(
        f"Pada hari {day}, perjalanan terlama adalah pukul {slowest:02d}.00, "
        f"yaitu {duration_text(hourly[slowest])}. Tercepat {duration_text(hourly[fastest])}. "
        "Pilih batangnya untuk berpindah jam."
    )
    hourly_chart(
        hourly,
        hour,
        f"Durasi tiap jam, tercepat pukul {fastest}.00 dan terlama pukul {slowest}.00",
        set_hour,
        key="hours",
    )
with by_factor:
    st.subheader("Yang memengaruhi durasi ini", anchor=False)
    st.caption("Dibandingkan dengan perjalanan taksi rata-rata di New York.")
    factor_chart(
        predictor().explain(start, end, hour, day_index),
        "Pengaruh tiap faktor terhadap durasi, dalam persen",
        key="factors",
    )
