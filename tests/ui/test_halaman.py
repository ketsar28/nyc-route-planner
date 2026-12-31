"""Menjalankan setiap halaman tanpa peramban dan memeriksa isinya."""

import json
from datetime import UTC, datetime

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from planner.places import PLACES


def open_page(path=None, **params):
    app = AppTest.from_file("../../nyc_app.py", default_timeout=60)
    for key, value in params.items():
        app.query_params[key] = value
    app.run()
    if path:
        app.switch_page(path).run()
    assert not app.exception
    return app


def component_data(app, key):
    """Data yang dikirim ke komponen peramban dengan kunci tertentu."""
    for element in app.get("bidi_component"):
        if f"-{key}-" in element.proto.id or element.proto.id.endswith(f"-{key}"):
            return json.loads(element.proto.json)
    raise AssertionError(f"Komponen {key} tidak ada")


def duration(app):
    return component_data(app, "result")["isi"][0]["nilai"]


def metrics(app):
    return {item["label"]: item["nilai"] for item in component_data(app, "summary")["isi"]}


@pytest.mark.parametrize(
    "moment, year",
    [
        (datetime(2027, 12, 31, 16, 59, tzinfo=UTC), 2027),
        (datetime(2027, 12, 31, 17, 0, tzinfo=UTC), 2028),
    ],
)
def test_tahun_di_kaki_halaman_berganti_sendiri(monkeypatch, moment, year):
    class Clock:
        now = staticmethod(moment.astimezone)

    monkeypatch.setattr("ui.tata_letak.datetime", Clock)
    blocks = [item.proto.body for item in open_page().get("html")]
    foot = [body for body in blocks if 'class="kaki"' in body]
    assert len(foot) == 1 and f"© {year} Muhammad Ketsar" in foot[0]


@pytest.mark.parametrize("path", [None, "app_pages/cara_kerja.py"])
def test_halaman_informasi_terbuka(path):
    open_page(path)


def test_durasi_awal_langsung_terisi():
    app = open_page("app_pages/durasi.py")
    assert app.selectbox(key="start").value == "Times Square"
    assert duration(app) == "1 jam 3 menit"
    assert component_data(app, "hours")["dipilih"] == 17


def test_mengganti_jam_mengubah_durasi():
    app = open_page("app_pages/durasi.py")
    app.slider(key="trip_hour").set_value(3).run()
    assert not app.exception
    assert duration(app) == "29 menit"


def test_tukar_titik():
    app = open_page("app_pages/durasi.py")
    app.button[0].click().run()
    assert app.selectbox(key="start").value == "Bandara JFK"
    assert app.selectbox(key="end").value == "Times Square"
    assert app.session_state["start_point"] == PLACES["Bandara JFK"]


def test_titik_yang_sama_diberi_penjelasan():
    app = open_page("app_pages/durasi.py")
    app.selectbox(key="end").set_value("Times Square").run()
    assert not app.exception
    assert "tempat yang sama" in app.info[0].value


def test_rute_contoh_langsung_tampil():
    app = open_page("app_pages/rute.py")
    values = metrics(app)
    assert values["Titik terlayani"] == "50 dari 50"
    assert values["Kendaraan terpakai"] == "4 dari 4"


def test_perubahan_baru_dihitung_setelah_tombol_ditekan():
    app = open_page("app_pages/rute.py")
    app.slider(key="stops").set_value(20).run()
    assert metrics(app)["Titik terlayani"] == "50 dari 50"
    assert "Pengaturan sudah berubah" in app.info[0].value

    next(button for button in app.button if button.label == "Susun rute").click().run()
    assert not app.exception
    assert metrics(app)["Titik terlayani"] == "20 dari 20"
    assert not app.info


def test_titik_yang_tidak_muat_diberitahukan():
    app = open_page("app_pages/rute.py")
    app.slider(key="stops").set_value(20)
    app.slider(key="fleet").set_value(1)
    app.number_input(key="limit").set_value(15)
    next(button for button in app.button if button.label == "Susun rute").click().run()
    assert not app.exception
    assert metrics(app)["Titik terlayani"] == "15 dari 20"
    assert app.warning


def test_titik_sendiri_meminta_daftar_lebih_dulu():
    app = open_page("app_pages/rute.py")
    app.segmented_control(key="source").set_value("Titik saya").run()
    assert not app.exception
    assert "Masukkan daftar titik" in app.info[0].value
    assert next(b for b in app.button if b.label == "Susun rute").disabled


def submit(app):
    next(button for button in app.button if button.label == "Susun rute").click().run()
    assert not app.exception


def test_kapasitas_yang_salah_dijelaskan():
    app = open_page("app_pages/rute.py")
    app.text_input(key="capacity").set_value("10, 20").run()
    assert not app.exception
    assert "Ada 4 kendaraan" in app.error[0].value
    assert next(b for b in app.button if b.label == "Susun rute").disabled


def test_kapasitas_membatasi_titik():
    app = open_page("app_pages/rute.py")
    app.slider(key="stops").set_value(20)
    app.text_input(key="capacity").set_value("4")
    submit(app)
    assert metrics(app)["Titik terlayani"] == "16 dari 20"


def test_biaya_tampil_setelah_tarif_diisi():
    app = open_page("app_pages/rute.py")
    app.number_input(key="wage").set_value(20.0).run()
    assert not app.exception
    assert any("Perkiraan biaya" in text.value for text in app.markdown)
    assert not app.info, "tarif tidak boleh menuntut rute disusun ulang"


def test_titik_sendiri_dengan_jam_dan_muatan():
    app = AppTest.from_file("../../nyc_app.py", default_timeout=60)
    app.session_state["own_stops"] = pd.DataFrame(
        {
            "name": ["Gudang", "Toko A", "Toko B", "Toko C"],
            "latitude": [40.75, 40.76, 40.72, 40.73],
            "longitude": [-73.99, -73.98, -74.0, -73.98],
            "load": [None, 2, 3, None],
            "opens": [None, "11.00", None, None],
            "closes": [None, None, "08.00", None],
        }
    )
    app.run()
    app.switch_page("app_pages/rute.py").run()
    app.segmented_control(key="source").set_value("Titik saya").run()
    submit(app)
    assert metrics(app)["Titik terlayani"] == "2 dari 3"
    assert "Toko B: jamnya sudah lewat" in app.warning[0].value
