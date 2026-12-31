import random

import pandas as pd
import streamlit as st

from planner.errors import PlannerError
from planner.export import duration_text, itinerary, maps_links, to_csv
from planner.optimizer import Settings
from planner.places import DAY_NAMES, ZONE_NAMES
from planner.service import RoutePlan
from planner.stops import MAX_STOPS, clean_stops, parse_stops, sample_stops
from ui.data import pool, predictor, route_plan
from ui.grafik import number_cards
from ui.peta import route_map
from ui.tata_letak import page_header
from ui.unggah import upload_box

SAMPLE, OWN = "Contoh acak", "Titik saya"
FIRST_STOP = "Titik pertama di daftar"
GOALS = {
    "seimbang": "Semua cepat selesai",
    "hemat": "Total perjalanan tersingkat",
}
GOAL_NOTES = {
    "seimbang": "Beban dibagi rata, jadi kendaraan terakhir kembali secepat mungkin.",
    "hemat": "Waktu di jalan sesedikit mungkin. Sebagian kendaraan bisa tidak terpakai.",
}
EFFORTS = {"Cepat": 2.0, "Teliti": 8.0}
TEMPLATE = (
    "nama,latitude,longitude\n"
    "Toko Times Square,40.7580,-73.9855\n"
    "Kantor Wall Street,40.7060,-74.0088\n"
    "Gudang Williamsburg,40.7145,-73.9565\n"
)

state = st.session_state
state.setdefault("own_stops", None)
state.setdefault("own_version", 0)
state.setdefault("own_error", None)
state.setdefault("submits", 0)


def load_own_stops() -> None:
    try:
        state.own_stops = parse_stops(state.upload.loaded["text"])
        state.own_error = None
        state.own_version += 1  # tabel dibuat baru, supaya suntingan lama tidak terbawa
    except PlannerError as error:
        state.own_error = str(error)


def clear_own_stops() -> None:
    state.own_stops, state.own_error = None, None


def shuffle() -> None:
    state.seed = random.randint(1, 9999)


def own_stops_editor() -> pd.DataFrame | None:
    """Unggah, periksa, ubah, dan hapus daftar titik milik pengguna."""
    loaded = state.own_stops is not None
    upload_box("Ganti daftar" if loaded else "Masukkan daftar titik", load_own_stops, key="upload")
    if state.own_error:
        st.error(state.own_error)
    if not loaded:
        st.caption(
            f"Butuh kolom latitude dan longitude, kolom nama boleh ada. Maksimal {MAX_STOPS} titik."
        )
        st.download_button("Unduh contoh CSV", TEMPLATE, "contoh-titik.csv", "text/csv")
        return None

    edited = st.data_editor(
        state.own_stops,
        key=f"own_editor_{state.own_version}",
        num_rows="dynamic",
        hide_index=True,
        height=260,
        column_config={
            "name": st.column_config.TextColumn("Nama", max_chars=80),
            "latitude": st.column_config.NumberColumn("Latitude", format="%.5f", required=True),
            "longitude": st.column_config.NumberColumn("Longitude", format="%.5f", required=True),
        },
        alt="Daftar titik yang diunggah, bisa diubah langsung",
    )
    st.button("Hapus daftar", on_click=clear_own_stops)
    try:
        return clean_stops(edited)
    except PlannerError as error:
        st.error(str(error))
        return None


def show_result(result: RoutePlan, request: dict) -> None:
    plan, stops = result.plan, request["stops"]
    start_minutes, count = request["hour"] * 60, len(stops)
    table = itinerary(plan, stops, request["depot_name"], start_minutes)

    def saved(saving: float) -> str:
        if not result.comparable or abs(saving) < 0.5:
            return ""
        return f"{abs(saving):.0f}% lebih {'cepat' if saving > 0 else 'lama'} dari cara manual"

    number_cards(
        [
            {
                "label": "Armada selesai dalam",
                "nilai": duration_text(plan.finish_seconds),
                "catatan": saved(result.finish_saving),
                "baik": True,
            },
            {
                "label": "Total waktu di jalan",
                "nilai": duration_text(plan.drive_seconds),
                "catatan": saved(result.drive_saving),
            },
            {
                "label": "Kendaraan terpakai",
                "nilai": f"{len(plan.routes)} dari {request['settings'].vehicles}",
            },
            {
                "label": "Titik terlayani",
                "nilai": f"{count - len(plan.skipped)} dari {count}",
            },
        ],
        key="summary",
        jump=state.submits if submitted else 0,
    )

    if plan.skipped:
        names = ", ".join(stops.iloc[node - 1]["name"] for node in plan.skipped[:6])
        more = f", dan {len(plan.skipped) - 6} lainnya" if len(plan.skipped) > 6 else ""
        st.warning(
            f"{names}{more}. Tambah kendaraan, perpanjang jam kerja, atau longgarkan batas titik.",
            title=f"{len(plan.skipped)} titik tidak muat dalam aturan ini",
        )
    if not plan.routes:
        return

    follow_roads = st.toggle(
        "Gambar mengikuti jalan",
        value=request["source"] == SAMPLE,
        key=f"follow_roads_{request['source']}",
        help="Bentuk jalan diambil dari layanan publik OSRM, jadi koordinat titik dikirim ke sana. "
        "Bila mati, rute digambar sebagai garis lurus. Urutan dan jadwalnya tidak berubah.",
    )
    route_map(
        plan,
        result.points,
        stops,
        request["depot_name"],
        start_minutes,
        follow_roads,
        key="route_map",
    )

    st.space("small")
    st.subheader("Jadwal per kendaraan", anchor=False)
    vehicles = {route.vehicle + 1: route for route in plan.routes}
    with st.container(horizontal=True, vertical_alignment="bottom"):
        chosen = st.segmented_control(
            "Kendaraan",
            list(vehicles),
            default=next(iter(vehicles)),
            required=True,
            key="vehicle",
        )
        st.download_button(
            "Unduh semua jadwal (CSV)", to_csv(table), "jadwal-armada.csv", "text/csv"
        )
    route = vehicles.get(chosen) or next(iter(vehicles.values()))
    st.caption(
        f"{len(route.visits)} titik, {duration_text(route.duration)} sampai kembali ke depot, "
        f"{duration_text(route.drive_seconds)} di antaranya di jalan."
    )
    st.dataframe(
        table[table["Kendaraan"] == route.vehicle + 1].drop(columns=["Kendaraan"]),
        hide_index=True,
        column_config={
            "Urutan": st.column_config.NumberColumn(width=62),
            "Titik": st.column_config.TextColumn(width=112),
            "Tiba": st.column_config.TextColumn(width=58),
            "Selesai": st.column_config.TextColumn(width=68),
            "Latitude": st.column_config.NumberColumn(format="%.5f"),
            "Longitude": st.column_config.NumberColumn(format="%.5f"),
        },
        alt=f"Jadwal kendaraan {route.vehicle + 1}",
    )
    links = maps_links(route, result.points)
    with st.container(horizontal=True):
        for number, link in enumerate(links, start=1):
            part = f", bagian {number} dari {len(links)}" if len(links) > 1 else ""
            st.link_button(f"Buka di Google Maps{part}", link)


page_header(
    "Susun rute armada",
    "Titik dibagi ke setiap kendaraan dan diurutkan supaya pengantaran cepat selesai.",
)

with st.container(key="tata_rute"):
    controls, output = st.columns([1, 2.9], gap="large")

with controls, st.container(key="atur_rute"):
    source = st.segmented_control(
        "Titik pengantaran",
        [SAMPLE, OWN],
        default=SAMPLE,
        required=True,
        key="source",
        width="stretch",
    )
    if source == SAMPLE:
        count = st.slider("Jumlah titik", 10, MAX_STOPS, 50, 5, key="stops", bind="query-params")
        seed = st.number_input(
            "Nomor contoh",
            1,
            9999,
            42,
            key="seed",
            bind="query-params",
            help="Nomor yang sama selalu memberi titik yang sama, jadi hasilnya bisa dibagikan.",
        )
        st.button("Acak titik lain", on_click=shuffle)
        stops, depots = sample_stops(pool(), count, int(seed)), list(ZONE_NAMES)
    else:
        stops, depots = own_stops_editor(), [FIRST_STOP, *ZONE_NAMES]

    depot_name = st.selectbox(
        "Berangkat dari",
        depots,
        depots.index("Penn Station") if source == SAMPLE else 0,
        key=f"depot_{'sample' if source == SAMPLE else 'own'}",
    )
    vehicles = st.slider("Jumlah kendaraan", 1, 8, 4, key="fleet", bind="query-params")
    day = st.selectbox("Hari", DAY_NAMES, 1, key="route_day", bind="query-params")
    hour = st.slider(
        "Jam berangkat", 0, 23, 9, format="%02d.00", key="route_hour", bind="query-params"
    )
    goal = st.radio(
        "Yang diutamakan",
        list(GOALS),
        format_func=GOALS.get,
        captions=list(GOAL_NOTES.values()),
        key="goal",
        bind="query-params",
    )
    with st.expander("Aturan lain"):
        service = st.number_input("Waktu bongkar per titik (menit)", 0, 120, 5, key="service")
        shift = st.number_input("Batas jam kerja (jam)", 1, 16, 8, key="shift")
        limit = st.number_input(
            "Batas titik per kendaraan",
            1,
            MAX_STOPS,
            None,
            placeholder="Tanpa batas",
            key="limit",
        )
        effort = st.segmented_control(
            "Pencarian",
            list(EFFORTS),
            default="Cepat",
            required=True,
            key="effort",
            help="Cepat mencari selama 2 detik, Teliti selama 8 detik.",
        )
    submitted = st.button("Susun rute", type="primary", width="stretch", disabled=stops is None)

request = None
if stops is not None:
    depot_label = depot_name
    if depot_name == FIRST_STOP:
        first = stops.iloc[0]
        depot, depot_label = (float(first["latitude"]), float(first["longitude"])), first["name"]
        stops = stops.iloc[1:].reset_index(drop=True)
    else:
        depot = tuple(float(v) for v in predictor().zone_centers[ZONE_NAMES.index(depot_name)])
    request = {
        "source": source,
        "depot": depot,
        "depot_name": depot_label,
        "stops": stops,
        "hour": hour,
        "day": DAY_NAMES.index(day),
        "settings": Settings(
            vehicles=vehicles,
            service_seconds=int(service) * 60,
            shift_seconds=int(shift) * 3600,
            max_stops=int(limit) if limit else None,
            goal=goal,
            search_seconds=EFFORTS[effort],
        ),
    }


def same(first: dict, second: dict) -> bool:
    return first["stops"].equals(second["stops"]) and all(
        first[key] == second[key] for key in first if key != "stops"
    )


# Kunjungan pertama langsung menampilkan contoh, supaya halaman tidak kosong.
if submitted or ("planned" not in state and request is not None and source == SAMPLE):
    state.planned = request
    state.submits += bool(submitted)

with output:
    planned = state.get("planned")
    if planned is None or planned["source"] != source:
        st.info(
            "Rute akan tampil di sini setelah Anda menekan Susun rute."
            if stops is not None
            else "Masukkan daftar titik terlebih dahulu. Rutenya akan tampil di sini."
        )
    else:
        if request is not None and not same(planned, request):
            st.info("Pengaturan sudah berubah. Tekan Susun rute untuk memperbarui hasil ini.")
        try:
            with st.spinner("Menyusun rute"):
                result = route_plan(
                    planned["depot"],
                    planned["stops"],
                    planned["hour"],
                    planned["day"],
                    planned["settings"],
                )
        except PlannerError as error:
            st.error(str(error))
        else:
            show_result(result, planned)
