"""Kiriman palsu dari browser: nilai yang tidak mungkin dihasilkan halaman aslinya."""

import ast
import base64
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from planner.errors import BusyError
from planner.limits import Quota
from ui import penjaga
from ui.penjaga import picked_point

ROUTE = "app_pages/rute.py"


def open_page(path, **params):
    app = AppTest.from_file("../../nyc_app.py", default_timeout=60)
    for key, value in params.items():
        app.query_params[key] = value
    app.run()
    app.switch_page(path).run()
    assert not app.exception
    return app


@pytest.mark.parametrize(
    "value",
    [
        None,
        "40.7,-73.9",
        [],
        {},
        {"latitude": 40.7},
        {"latitude": "nan", "longitude": -73.9},
        {"latitude": 1e999, "longitude": -73.9},
        {"latitude": 10**400, "longitude": -73.9},
        {"latitude": {"a": 1}, "longitude": -73.9},
        {"latitude": 400, "longitude": -73.9},
    ],
)
def test_koordinat_palsu_diabaikan(value):
    assert picked_point(value) is None


def test_koordinat_asli_diterima():
    assert picked_point({"latitude": 40.7, "longitude": -73.9, "id": 1}) == (40.7, -73.9)


@pytest.mark.parametrize(
    "params",
    [
        {"stops": "99999999", "fleet": "-1", "route_hour": "999", "seed": "1e999"},
        {"stops": "<script>alert(1)</script>", "goal": "' OR 1=1 --", "route_day": "../../etc"},
        {"stops": "\x00", "fleet": "9" * 5000, "goal": "{{7*7}}"},
    ],
)
def test_alamat_halaman_yang_diubah_kembali_ke_bawaan(params):
    app = open_page(ROUTE, **params)
    planned = app.session_state["planned"]
    assert len(planned["stops"]) == 50 and planned["hour"] == 9
    assert planned["settings"].vehicles == 4 and planned["settings"].goal == "seimbang"


@pytest.mark.parametrize(
    "key, value", [("wage", 1e308), ("per_km", float("inf")), ("service", 10**9), ("shift", 5000)]
)
def test_angka_di_luar_batas_dibuang(key, value):
    app = open_page(ROUTE)
    before = app.number_input(key=key).value
    app.number_input(key=key).set_value(value).run()
    assert not app.exception
    assert app.session_state[key] == before


@pytest.mark.parametrize(
    "loaded",
    [
        {},
        "teks biasa",
        {"workbook": "bukan base64!"},
        {"workbook": "é東"},
        {"workbook": None},
        {"workbook": base64.b64encode(b"PK palsu").decode()},
        {"text": {"a": 1}},
        {"text": "\x00\x01\x02"},
    ],
)
def test_unggahan_palsu_dijelaskan(loaded):
    """Memanggil fungsi penerima langsung, karena AppTest tidak bisa mengisi komponen."""
    state = run_callback("load_own_stops", upload=SimpleNamespace(loaded=loaded))
    assert state["own_error"] and state["own_stops"] is None


@pytest.mark.parametrize("picked", [None, {}, {"label": "x"}, {"latitude": "a", "longitude": "b"}])
def test_alamat_palsu_tidak_menambah_titik(picked):
    state = run_callback("add_address", stop_address=SimpleNamespace(picked=picked))
    assert state["own_stops"] is None


def run_callback(name, **values):
    """Menjalankan satu fungsi dari halaman rute dengan keadaan buatan."""
    tree = ast.parse((Path(__file__).parents[2] / ROUTE).read_text(encoding="utf-8"))
    keep = (ast.Import, ast.ImportFrom)
    body = [
        node
        for node in tree.body
        if isinstance(node, keep) or (isinstance(node, ast.FunctionDef) and node.name == name)
    ]

    class State(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    state = State(own_stops=None, own_version=0, own_error=None, **values)
    scope = {"state": state}
    exec(compile(ast.Module(body, []), ROUTE, "exec"), scope)
    scope[name]()
    return state


def test_pengunjung_yang_melebihi_jatah_diminta_menunggu(monkeypatch):
    monkeypatch.setattr(penjaga, "visitor", lambda: "203.0.113.9")
    monkeypatch.setattr(penjaga, "_searches", Quota(1, 300))
    app = open_page(ROUTE)
    next(button for button in app.button if button.label == "Susun rute").click().run()
    assert not app.exception
    assert any("terlalu banyak" in item.value for item in app.error)
    assert app.session_state["planned"]  # hasil sebelumnya tetap tampil


def test_pencarian_alamat_dijatah(monkeypatch):
    monkeypatch.setattr(penjaga, "visitor", lambda: "203.0.113.9")
    monkeypatch.setattr(penjaga, "_addresses", Quota(3, 600))
    monkeypatch.setattr(penjaga, "find_all", lambda texts: [None] * len(texts))
    assert penjaga.find_addresses(["a", "b"]) == [None, None]
    with pytest.raises(BusyError):
        penjaga.find_addresses(["c", "d"])


def test_tanpa_nginx_tidak_dijatah(monkeypatch):
    monkeypatch.setattr(penjaga, "visitor", lambda: None)
    monkeypatch.setattr(penjaga, "_searches", Quota(0, 300))
    penjaga.count_search()
