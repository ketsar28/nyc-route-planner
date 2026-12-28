import pytest

from planner.errors import PlannerError
from planner.geo import in_service_area
from planner.stops import parse_stops, sample_stops


def test_contoh_acak_bisa_diulang(pool):
    assert sample_stops(pool, 20, 7).equals(sample_stops(pool, 20, 7))
    assert not sample_stops(pool, 20, 7).equals(sample_stops(pool, 20, 8))


def test_titik_di_luar_kota_dibuang_dari_contoh(pool):
    assert len(pool) > 19_000
    assert in_service_area(pool["latitude"], pool["longitude"]).all()


@pytest.mark.parametrize(
    "text",
    [
        "nama,latitude,longitude\nToko A,40.75,-73.98\nToko B,40.72,-74.00",
        "Nama;Lat;Lng\nToko A;40.75;-73.98\nToko B;40.72;-74.00",
        "\ufefflongitude\tlatitude\tname\n-73.98\t40.75\tToko A\n-74.00\t40.72\tToko B",
        "Toko A, 40.75, -73.98\nToko B, 40.72, -74.00",
    ],
)
def test_membaca_berbagai_bentuk_tabel(text):
    stops = parse_stops(text)
    assert stops["name"].tolist() == ["Toko A", "Toko B"]
    assert stops["latitude"].tolist() == [40.75, 40.72]
    assert stops["longitude"].tolist() == [-73.98, -74.0]


def test_koordinat_saja_mendapat_nama_otomatis():
    assert parse_stops("40.75, -73.98\n\n40.72, -74.00\n")["name"].tolist() == [
        "Titik 1",
        "Titik 2",
    ]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "kosong"),
        ("kota,negara\nNew York,AS", "tidak ditemukan"),
        ("lat,lon\n40.75,-73.98\nabc,-74.0", "baris 2 bukan angka"),
        ("lat,lon\n40.75,-73.98\n-6.2,106.8", "baris 2 berada di luar"),
        ("lat,lon\n40.75,-73.98", "Jumlah titik"),
        ("lat,lon\n" + "40.75,-73.98\n" * 101, "Jumlah titik"),
    ],
)
def test_isi_yang_salah_dijelaskan(text, message):
    with pytest.raises(PlannerError, match=message):
        parse_stops(text)
