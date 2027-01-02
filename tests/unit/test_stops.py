import io
import time
import zipfile

import pandas as pd
import pytest

from planner.errors import PlannerError
from planner.geo import in_service_area
from planner.stops import clean_name, minutes_of, parse_stops, parse_workbook, sample_stops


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


def workbook(rows):
    buffer = io.BytesIO()
    pd.DataFrame(rows).to_excel(buffer, index=False)
    return buffer.getvalue()


def test_membaca_muatan_dan_jam():
    stops = parse_stops(
        "nama,latitude,longitude,muatan,buka,tutup\n"
        "A,40.75,-73.98,12,8:00,13.30\nB,40.72,-74.00,,,\n"
    )
    assert stops["load"].tolist()[0] == 12
    assert pd.isna(stops["load"][1])
    assert stops["opens"].tolist() == ["08.00", None]
    assert stops["closes"].tolist() == ["13.30", None]


@pytest.mark.parametrize(
    ("text", "minutes"),
    [("13", 780), ("13.3", 810), ("13.05", 785), ("08:15:00", 495), ("24:00", 1440), ("", None)],
)
def test_membaca_jam(text, minutes):
    assert minutes_of(text) == minutes


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (",muatan\nA,40.75,-73.98,2\nB,40.72,-74.0,banyak", "Muatan di baris 2"),
        (",muatan\nA,40.75,-73.98,-1\nB,40.72,-74.0,1", "Muatan di baris 1"),
        (",buka\nA,40.75,-73.98,9\nB,40.72,-74.0,25.00", "Jam di baris 2"),
        (",buka,tutup\nA,40.75,-73.98,13,9\nB,40.72,-74.0,,", "Jam tutup di baris 1"),
    ],
)
def test_muatan_dan_jam_yang_salah_ditolak(extra, message):
    with pytest.raises(PlannerError, match=message):
        parse_stops("nama,latitude,longitude" + extra)


def test_membaca_excel_dengan_koma_desimal():
    stops = parse_workbook(
        workbook(
            [
                {"Nama": "A", "Lintang": "40,75", "Bujur": "-73,98", "Buka": 13.3},
                {"Nama": "B", "Lintang": 40.72, "Bujur": -74.0, "Buka": None},
            ]
        )
    )
    assert stops["latitude"].tolist() == [40.75, 40.72]
    assert stops["opens"].tolist() == ["13.30", None]


@pytest.mark.parametrize("content", [b"", b"bukan excel", b"PK\x03\x04rusak"])
def test_excel_rusak_ditolak(content):
    with pytest.raises(PlannerError, match="Excel"):
        parse_workbook(content)


def test_excel_kosong_ditolak():
    with pytest.raises(PlannerError, match="latitude"):
        parse_workbook(workbook([]))


# Isi yang dulu membuat server sibuk lama atau memakan banyak memori.
@pytest.mark.parametrize(
    "text",
    [
        "a" + "\t" * 199_000 + "x",
        "\n".join(["a" + "\t " * 990 + "x"] * 100),
        "\n".join(["lat,lon"] + ["," * 1990] * 99),
        "lat,lon\n" + "40.75,-73.98\n" * 50_000,
    ],
    ids=["satu baris tab", "tab dan spasi", "ribuan koma", "terlalu besar"],
)
def test_isi_yang_memberatkan_ditolak_dengan_cepat(text):
    began = time.process_time()
    with pytest.raises(PlannerError):
        parse_stops(text)
    assert time.process_time() - began < 3


def repack(sheet: str) -> bytes:
    """Berkas Excel sah yang isi lembarnya diganti."""
    source, target = io.BytesIO(workbook([{"lat": 1, "lon": 1}])), io.BytesIO()
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as new:
        for item in old.infolist():
            changed = item.filename.endswith("sheet1.xml")
            new.writestr(item.filename, sheet if changed else old.read(item.filename))
    return target.getvalue()


def test_excel_berisi_entitas_berantai_ditolak():
    entities = '<!ENTITY a "aaaaaaaaaa">' + "".join(
        f'<!ENTITY {name} "{f"&{before};" * 10}">'
        for before, name in zip("abcdefgh", "bcdefghi", strict=True)
    )
    with pytest.raises(PlannerError, match="tidak terbaca"):
        parse_workbook(repack(f"<!DOCTYPE x [{entities}]><worksheet>&i;</worksheet>"))


def test_excel_yang_mengembang_ditolak():
    content = repack("<worksheet>" + " " * 6_000_000 + "</worksheet>")
    assert len(content) < 200_000
    with pytest.raises(PlannerError, match="terlalu besar"):
        parse_workbook(content)


def test_muatan_raksasa_ditolak():
    with pytest.raises(PlannerError, match="Muatan di baris 1"):
        parse_stops("lat,lon,muatan\n40.75,-73.98,1e300\n40.72,-74.0,1")


def test_nama_berkoma_tetap_utuh():
    stops = parse_stops("Toko A, lantai 2, 40.75, -73.98\n40.72\t-74.0")
    assert stops["name"].tolist() == ["Toko A, lantai 2", "Titik 2"]


def test_huruf_tak_terlihat_di_nama_dibuang():
    stops = parse_stops("nama,lat,lon\nTo\x01ko\u202eexe,40.75,-73.98\n\u200f,40.72,-74.0")
    assert stops["name"].tolist() == ["To ko exe", "Titik 2"]
    clean = [clean_name(text) for text in ("a\nb", "x" * 200, "\ud800", "Café 東京")]
    assert clean == ["a b", "x" * 80, "", "Café 東京"]
