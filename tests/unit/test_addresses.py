import io
import json
from urllib.error import URLError

import pytest

from planner import addresses
from planner.addresses import Address, find, find_all
from planner.errors import PlannerError
from planner.stops import parse_stops


def answer(*features):
    return {
        "features": [
            {
                "geometry": {"coordinates": [lon, lat]},
                "properties": {"label": label, "confidence": confidence},
            }
            for label, lat, lon, confidence in features
        ]
    }


@pytest.fixture(autouse=True)
def service(monkeypatch):
    """Pengganti layanan alamat, supaya tes tidak memakai internet."""
    find.cache_clear()
    replies = {
        "350 5th Ave": answer(("350 5 AVENUE", 40.7484, -73.9857, 1)),
        "Albany": answer(("ALBANY", 42.65, -73.75, 1)),
        "Jalan Mirip": answer(("MIRIP STREET", 40.7, -73.9, 0.3)),
    }
    monkeypatch.setattr(addresses, "_ask", lambda text: replies.get(text, answer()))
    yield
    find.cache_clear()


def test_alamat_menjadi_koordinat():
    assert find("350 5th Ave") == Address("350 5 AVENUE", 40.7484, -73.9857)


@pytest.mark.parametrize("text", ["tidak ada", "Albany", "Jalan Mirip"])
def test_hasil_yang_meragukan_ditolak(text):
    assert find(text) is None


def test_layanan_mati_dijelaskan(monkeypatch):
    def broken(_):
        raise URLError("mati")

    monkeypatch.setattr(addresses, "_ask", broken)
    with pytest.raises(PlannerError, match="tidak bisa dihubungi"):
        find("350 5th Ave")


def test_jawaban_rusak_tidak_menggagalkan_aplikasi(monkeypatch):
    monkeypatch.setattr(addresses, "_ask", lambda _: json.load(io.StringIO("<html>")))
    with pytest.raises(PlannerError):
        find("350 5th Ave")


def test_daftar_boleh_berisi_alamat_saja():
    stops = parse_stops("alamat\n350 5th Ave\n350 5th Ave", find_all)
    assert stops["name"].tolist() == ["350 5th Ave"] * 2
    assert stops["latitude"].tolist() == [40.7484] * 2


def test_koordinat_yang_sudah_ada_tidak_dicari_ulang():
    stops = parse_stops(
        "nama,alamat,latitude,longitude\nA,Albany,40.75,-73.98\nB,350 5th Ave,,", find_all
    )
    assert stops["latitude"].tolist() == [40.75, 40.7484]


def test_alamat_yang_tidak_ditemukan_disebutkan():
    with pytest.raises(PlannerError, match="tidak ada"):
        parse_stops("alamat\n350 5th Ave\ntidak ada", find_all)


def test_tanpa_pencari_alamat_koordinat_tetap_wajib():
    with pytest.raises(PlannerError, match="latitude"):
        parse_stops("alamat,kota\n350 5th Ave,NY")
