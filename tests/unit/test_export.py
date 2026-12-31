import io

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from planner.driver_sheet import driver_sheets
from planner.export import (
    ROAD_RATIO,
    clock,
    duration_text,
    itinerary,
    maps_links,
    plan_cost,
    route_distance_km,
    to_csv,
    to_excel,
)
from planner.optimizer import Orders, Plan, build_route

POINTS = np.array([[40.75, -73.99], [40.76, -73.98], [40.74, -73.97]])
MATRIX = np.array([[0, 600, 900], [600, 0, 300], [900, 300, 0]])
STOPS = pd.DataFrame(
    {"name": ["=1+1", "Toko B"], "latitude": [40.76, 40.74], "longitude": [-73.98, -73.97]}
)


@pytest.mark.parametrize(
    ("start", "seconds", "expected"),
    [(540, 0, "09.00"), (540, 4500, "10.15"), (1430, 1200, "00.10")],
)
def test_jam_dinding(start, seconds, expected):
    assert clock(start, seconds) == expected


@pytest.mark.parametrize(
    ("seconds", "expected"), [(0, "0 menit"), (3600, "1 jam"), (7500, "2 jam 5 menit")]
)
def test_teks_durasi(seconds, expected):
    assert duration_text(seconds) == expected


def test_jadwal_berakhir_di_depot():
    table = itinerary(Plan([build_route(0, [1, 2], MATRIX, 300)], []), STOPS, "Gudang", 540)
    assert table["Titik"].tolist() == ["=1+1", "Toko B", "Kembali ke Gudang"]
    assert table["Tiba"].tolist() == ["09.10", "09.20", "09.40"]
    assert table["Menit di jalan"].sum() == 30


def test_csv_tidak_menjalankan_rumus():
    table = itinerary(Plan([build_route(0, [1, 2], MATRIX, 0)], []), STOPS, "Gudang", 540)
    text = to_csv(table).decode("utf-8-sig")
    assert "'=1+1" in text
    assert table["Titik"][0] == "=1+1", "tabel asli tidak boleh ikut berubah"


def test_tautan_peta_dipecah_saat_titik_terlalu_banyak():
    points = np.column_stack([np.linspace(40.7, 40.8, 26), np.full(26, -73.98)])
    links = maps_links(build_route(0, list(range(1, 26)), np.ones((26, 26)), 0), points)
    assert len(links) == 3
    assert all(link.count("%7C") <= 8 for link in links)
    # Akhir satu bagian menjadi awal bagian berikutnya.
    assert links[0].split("destination=")[1].split("&")[0] in links[1].split("&destination")[0]


def small_plan():
    return Plan(
        [build_route(0, [1], MATRIX, 300), build_route(1, [2], MATRIX, 300)],
        [],
    )


def test_excel_satu_lembar_per_kendaraan_tanpa_rumus():
    book = load_workbook(io.BytesIO(to_excel(itinerary(small_plan(), STOPS, "Gudang", 540))))
    assert book.sheetnames == ["Kendaraan 1", "Kendaraan 2"]
    cell = book["Kendaraan 1"]["B2"]
    assert (cell.value, cell.data_type) == ("=1+1", "s")
    heads = [cell.value for cell in book["Kendaraan 1"][1]]
    assert "Muatan" not in heads, "kolom yang tidak dipakai tidak ikut"


def test_jadwal_memuat_waktu_tunggu_dan_muatan():
    stops = STOPS.assign(load=[None, 4])
    route = build_route(0, [1, 2], MATRIX, 0, Orders(windows=((1200, 9000), None)))
    table = itinerary(Plan([route], []), stops, "Gudang", 540)
    assert table["Menit menunggu"].tolist() == [10, 0, 0]
    assert table["Muatan"].tolist()[:2] == [1, 4]
    assert table["Selesai"][0] == "09.20"
    assert "Muatan" in to_csv(table).decode("utf-8-sig")


def test_biaya_dari_upah_dan_jarak():
    plan = small_plan()
    hours = sum(route.duration for route in plan.routes) / 3600
    km = sum(route_distance_km(route, POINTS) for route in plan.routes)
    assert plan_cost(plan, POINTS, 20, 0) == pytest.approx(20 * hours)
    assert plan_cost(plan, POINTS, 0, 2) == pytest.approx(2 * km * ROAD_RATIO)


def test_lembar_sopir_satu_halaman_per_kendaraan():
    stops = STOPS.assign(name=["Toko Łódź 東京", "Toko B"])
    table = itinerary(small_plan(), stops, "Gudang", 540)
    content = driver_sheets(small_plan(), table, POINTS, "Senin, berangkat pukul 09.00")
    assert content.startswith(b"%PDF")
    assert content.count(b"/Type /Page\n") == 2
