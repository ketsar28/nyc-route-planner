"""Menjalankan setiap halaman tanpa peramban dan memeriksa isinya."""

import json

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


@pytest.mark.parametrize("path", [None, "app_pages/cara_kerja.py"])
def test_halaman_informasi_terbuka(path):
    open_page(path)


def test_durasi_awal_langsung_terisi():
    app = open_page("app_pages/durasi.py")
    assert app.selectbox(key="start").value == "Times Square"
    assert duration(app) == "1 jam 5 menit"
    assert component_data(app, "hours")["dipilih"] == 17


def test_mengganti_jam_mengubah_durasi():
    app = open_page("app_pages/durasi.py")
    app.slider(key="trip_hour").set_value(3).run()
    assert not app.exception
    assert duration(app) == "30 menit"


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
