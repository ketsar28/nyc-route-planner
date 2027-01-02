import base64
import random
import re

import pandas as pd
import streamlit as st

from planner.driver_sheet import driver_sheets
from planner.errors import BusyError, PlannerError
from planner.export import (
    duration_text,
    itinerary,
    maps_links,
    plan_cost,
    to_csv,
    to_excel,
)
from planner.optimizer import Settings, read_capacities
from planner.places import DAY_NAMES, ZONE_NAMES
from planner.service import RoutePlan
from planner.stops import (
    MAX_STOPS,
    clean_name,
    clean_stops,
    parse_stops,
    parse_workbook,
    sample_stops,
)
from ui.alamat import address_box
from ui.data import pool, predictor, route_plan
from ui.grafik import number_cards
from ui.jadwal import schedule_table
from ui.penjaga import count_search, find_addresses, picked_point
from ui.peta import route_map
from ui.tata_letak import page_header
from ui.teks import plain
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
MAX_RATE = 10_000.0  # USD
TEMPLATE = (
    "nama,alamat,latitude,longitude,muatan,buka,tutup\n"
    "Toko Times Square,,40.7580,-73.9855,3,,\n"
    "Kantor Wall Street,,40.7060,-74.0088,1,09.00,12.00\n"
    "Gudang Williamsburg,,40.7145,-73.9565,5,13.00,\n"
    "Lobi Empire State,350 5th Ave New York,,,2,,17.00\n"
)

state = st.session_state
state.setdefault("own_stops", None)
state.setdefault("own_version", 0)
state.setdefault("own_error", None)
state.setdefault("submits", 0)


def load_own_stops() -> None:
    try:
        loaded = state.upload.loaded
        if "workbook" in loaded:
            content = base64.b64decode(str(loaded["workbook"]))
            state.own_stops = parse_workbook(content, find_addresses)
        else:
            state.own_stops = parse_stops(str(loaded["text"]), find_addresses)
        state.own_error = None
        state.own_version += 1  # tabel dibuat baru, supaya suntingan lama tidak terbawa
    except PlannerError as error:
        state.own_error = str(error)
    except (ValueError, KeyError, TypeError):
        state.own_error = "Berkasnya tidak terbaca. Coba unggah lagi."


def add_address() -> None:
    """Menambah satu baris dari kotak pencarian, tanpa membuang suntingan di tabel."""
    picked = state.stop_address.picked
    point = picked_point(picked)
    if point is None:
        return
    row = {
        "name": clean_name(str(picked.get("label", ""))),
        "latitude": point[0],
        "longitude": point[1],
    }
    current = state.get("own_edited")
    if current is None:
        current = pd.DataFrame(columns=["name", "latitude", "longitude", "load", "opens", "closes"])
    state.own_stops = pd.concat([current, pd.DataFrame([row])], ignore_index=True)
    state.own_error = None
    state.own_version += 1


def clear_own_stops() -> None:
    state.own_stops, state.own_error, state.own_edited = None, None, None


def shuffle() -> None:
    state.seed = random.randint(1, 9999)


def own_stops_editor() -> pd.DataFrame | None:
    """Unggah, periksa, ubah, dan hapus daftar titik milik pengguna."""
    loaded = state.own_stops is not None
    upload_box("Ganti daftar" if loaded else "Masukkan daftar titik", load_own_stops, key="upload")
    if state.own_error:
        st.error(plain(state.own_error))
    address_box("Tambah titik dari alamat", add_address, key="stop_address")
    if not loaded:
        st.caption(
            "Isi berkasnya kolom alamat, atau latitude dan longitude. Kolom nama, muatan, buka, "
            f"dan tutup boleh ada. Maksimal {MAX_STOPS} titik. Alamat dicari lewat NYC GeoSearch, "
            "layanan milik kota New York."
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
            "load": st.column_config.NumberColumn("Muatan", min_value=0, step=1),
            "opens": st.column_config.TextColumn("Buka", help="Contoh: 09.00", max_chars=8),
            "closes": st.column_config.TextColumn("Tutup", help="Contoh: 17.00", max_chars=8),
        },
        alt="Daftar titik yang diunggah, bisa diubah langsung",
    )
    state.own_edited = edited
    st.button("Hapus daftar", on_click=clear_own_stops)
    try:
        return clean_stops(edited)
    except PlannerError as error:
        st.error(str(error))
        return None


def dollars(amount: float) -> str:
    # Garis miring mencegah Streamlit membaca tanda dolar sebagai rumus.
    return "\\$" + f"{amount:,.0f}".replace(",", ".")


def show_cost(result: RoutePlan) -> None:
    """Dihitung dari hasil yang sudah ada, jadi mengganti tarif tidak menyusun ulang rute."""
    per_hour, per_km = state.get("wage") or 0, state.get("per_km") or 0
    if not (per_hour or per_km):
        return
    cost, manual = (
        plan_cost(plan, result.points, per_hour, per_km) for plan in (result.plan, result.manual)
    )
    text = f"Perkiraan biaya **{dollars(cost)}**"
    if result.comparable and round(manual) != round(cost):
        word = "lebih hemat" if cost < manual else "lebih mahal"
        text += f", {dollars(abs(manual - cost))} {word} dari cara manual"
    st.markdown(f"{text}.")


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
        groups: dict[str, list[str]] = {}
        for node in plan.skipped:
            groups.setdefault(result.skip_reasons[node], []).append(stops.iloc[node - 1]["name"])
        lines = []
        for reason, names in groups.items():
            more = f", dan {len(names) - 6} lainnya" if len(names) > 6 else ""
            lines.append(f"{plain(', '.join(names[:6]))}{more}: {reason}.")
        st.warning(
            "\n\n".join([*lines, "Tambah kendaraan, ubah jam, atau longgarkan aturannya."]),
            title=f"{len(plan.skipped)} titik tidak muat dalam aturan ini",
        )
    if not plan.routes:
        return
    show_cost(result)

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
    vehicles = {route.vehicle + 1: route for route in plan.routes}
    subtitle = f"{request['day_name']}, berangkat pukul {request['hour']:02d}.00 dari "
    subtitle += request["depot_name"]
    with st.container(
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
        key="kepala_jadwal",
    ):
        st.subheader("Jadwal per kendaraan", anchor=False, width="content")
        with st.container(horizontal=True, width="content", gap="xsmall"):
            # Isi berkas baru dibuat saat tombolnya ditekan, supaya halaman tetap ringan.
            st.download_button(
                "Lembar sopir (PDF)",
                lambda: driver_sheets(plan, table, result.points, subtitle),
                "lembar-sopir.pdf",
                "application/pdf",
            )
            st.download_button(
                "Excel",
                lambda: to_excel(table),
                "jadwal-armada.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
            st.download_button("CSV", lambda: to_csv(table), "jadwal-armada.csv", "text/csv")
    chosen = st.segmented_control(
        "Kendaraan",
        list(vehicles),
        default=next(iter(vehicles)),
        required=True,
        key="vehicle",
    )
    route = vehicles.get(chosen) or next(iter(vehicles.values()))
    st.caption(
        f"{len(route.visits)} titik, {duration_text(route.duration)} sampai kembali ke depot, "
        f"{duration_text(route.drive_seconds)} di antaranya di jalan."
    )
    rows = table[table["Kendaraan"] == route.vehicle + 1]
    waits = {}
    if rows["Menit menunggu"].any():
        waits["Menunggu"] = rows["Menit menunggu"].map(lambda m: f"{m} mnt" if m else "")
    schedule_table(
        pd.DataFrame(
            {
                "No": rows["Urutan"],
                "Titik": rows["Titik"],
                "Tiba": rows["Tiba"],
                "Selesai": rows["Selesai"],
                "Di jalan": rows["Menit di jalan"].astype(str) + " mnt",
                **waits,
            }
        ),
        f"Jadwal kendaraan {route.vehicle + 1}",
        minor=("Selesai",),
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

# Angka tak terhingga seperti ?seed=1e999 membuat halaman galat, karena Streamlit tidak
# menyaringnya. Alamat seperti itu diabaikan, dan nomor contohnya kembali ke bawaan.
if "seed_from_url" not in state:
    state.seed_from_url = bool(re.fullmatch("[0-9]{1,4}", st.query_params.get("seed", "1")))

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
            bind="query-params" if state.seed_from_url else None,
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
        capacity_text = st.text_input(
            "Kapasitas muatan per kendaraan",
            key="capacity",
            max_chars=200,
            placeholder="Tanpa batas",
            help="Satu angka untuk semua, atau satu per kendaraan, misalnya 100, 80, 60. "
            "Muatan tiap titik diambil dari kolom muatan. Bila kosong, dihitung 1.",
        )
        effort = st.segmented_control(
            "Pencarian",
            list(EFFORTS),
            default="Cepat",
            required=True,
            key="effort",
            help="Cepat mencari selama 2 detik, Teliti selama 8 detik.",
        )
    with st.expander("Perkiraan biaya"):
        st.number_input(
            "Upah sopir per jam (USD)", 0.0, MAX_RATE, None, key="wage", placeholder="0"
        )
        st.number_input(
            "Biaya kendaraan per km (USD)", 0.0, MAX_RATE, None, key="per_km", placeholder="0"
        )
        st.caption("Jarak jalan diperkirakan 1,5 kali garis lurus. Rutenya tidak berubah.")
    try:
        capacities = read_capacities(capacity_text, vehicles)
    except PlannerError as error:
        st.error(str(error))
        capacities, stops = (), None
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
        "day_name": day,
        "settings": Settings(
            vehicles=vehicles,
            service_seconds=int(service) * 60,
            shift_seconds=int(shift) * 3600,
            max_stops=int(limit) if limit else None,
            goal=goal,
            search_seconds=EFFORTS[effort],
            capacities=capacities,
        ),
    }


def same(first: dict, second: dict) -> bool:
    return first["stops"].equals(second["stops"]) and all(
        first[key] == second[key] for key in first if key != "stops"
    )


refused = None
# Kunjungan pertama langsung menampilkan contoh, supaya halaman tidak kosong.
if submitted or ("planned" not in state and request is not None and source == SAMPLE):
    try:
        count_search()
        state.planned = request
        state.submits += bool(submitted)
    except BusyError as error:
        refused = str(error)

with output:
    if refused:
        st.error(refused)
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
