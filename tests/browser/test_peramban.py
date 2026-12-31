"""Memakai aplikasi seperti pengunjung sungguhan, di Google Chrome.

Jalankan dengan: pytest -m browser
"""

import io
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image, ImageChops
from playwright.sync_api import expect, sync_playwright

pytestmark = pytest.mark.browser

ROOT = Path(__file__).resolve().parents[2]
CSV = "nama,latitude,longitude\nToko A,40.7580,-73.9855\nToko B,40.7060,-74.0088\nToko C,40.7145,-73.9565\n"  # noqa: E501
WAIT = 45_000  # batas atas saja, tes lanjut begitu halamannya siap
BLANK_MAP = {"version": 8, "sources": {}, "layers": []}
ADDRESSES = {
    "features": [
        {
            "geometry": {"coordinates": [-73.9857, 40.7484]},
            "properties": {"label": "350 5 AVENUE, New York, NY, USA"},
        }
    ]
}

expect.set_options(timeout=WAIT)


@pytest.fixture(scope="module")
def url():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [sys.executable, "-m", "streamlit", "run", "nyc_app.py"]
    options = ["--server.headless=true", "--server.address=127.0.0.1", f"--server.port={port}"]
    server = subprocess.Popen(
        [*command, *options], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    address = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"{address}/_stcore/health", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        yield address
    finally:
        server.terminate()
        server.wait(10)


@pytest.fixture(scope="module")
def chrome():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", args=["--enable-unsafe-swiftshader"])
        yield browser
        browser.close()


@pytest.fixture
def page(chrome):
    context = chrome.new_context(viewport={"width": 1280, "height": 900})
    tab = context.new_page()
    tab.set_default_timeout(WAIT)
    # Layanan peta publik tidak dipanggil dari tes, supaya hasilnya tidak bergantung internet.
    context.route("**/basemaps.cartocdn.com/**", lambda route: route.fulfill(json=BLANK_MAP))
    context.route("**/router.project-osrm.org/**", lambda route: route.abort())
    context.route("**/geosearch.planninglabs.nyc/**", lambda route: route.fulfill(json=ADDRESSES))
    errors = []
    tab.on("pageerror", lambda error: errors.append(str(error)))
    # Galat di dalam komponen ditangkap Streamlit dan hanya ditulis di konsol.
    tab.on(
        "console",
        lambda note: errors.append(note.text) if "BidiComponent Error" in note.text else None,
    )
    yield tab
    context.close()
    assert not errors


def drop_or_paste(page, event, text=None, filename=None):
    """Mengirim berkas atau teks ke badan halaman, bukan ke kotak unggah."""
    page.evaluate(
        """([event, text, filename]) => {
          const data = new DataTransfer();
          if (filename) data.items.add(new File([text], filename));
          else data.setData("text/plain", text);
          const options = { bubbles: true, cancelable: true };
          document.body.dispatchEvent(event === "paste"
            ? new ClipboardEvent("paste", { ...options, clipboardData: data })
            : new DragEvent(event, { ...options, dataTransfer: data }));
        }""",
        [event, text, filename],
    )


def open_own_stops(page, url):
    page.goto(f"{url}/rute")
    page.get_by_role("radio", name="Titik saya").click()
    expect(page.get_by_text("Masukkan daftar titik", exact=True)).to_be_visible()


def test_menu_membuka_semua_halaman(page, url):
    page.goto(url)
    for name, heading in (
        ("Rute armada", "Susun rute armada"),
        ("Durasi perjalanan", "Berapa lama perjalanannya?"),
        ("Cara kerja", "Cara kerja"),
    ):
        page.get_by_role("link", name=name, exact=True).first.click()
        expect(page.get_by_role("heading", name=heading, level=1)).to_be_visible()


def expect_scheme(page, theme):
    expect(page.get_by_test_id("stApp")).to_have_css("color-scheme", theme)


@pytest.mark.parametrize(("start", "other"), [("light", "dark"), ("dark", "light")])
def test_tombol_tema_berlaku_di_semua_halaman(page, url, start, other):
    page.emulate_media(color_scheme=start)
    page.goto(f"{url}/rute?stops=10&fleet=2")
    expect(page.locator(".jadwal")).to_be_visible()
    page.get_by_role("radio", name="Titik saya").click()
    expect(page.get_by_text("Masukkan daftar titik", exact=True)).to_be_visible()
    names = {"dark": "Mode gelap", "light": "Mode terang"}
    page.get_by_role("button", name=names[other]).click()
    expect(page.get_by_role("button", name=names[start])).to_be_visible()
    expect_scheme(page, other)
    # Isian tidak hilang, dan pilihannya diingat saat halaman lain dibuka langsung.
    expect(page.get_by_text("Masukkan daftar titik", exact=True)).to_be_visible()
    expect(page.get_by_test_id("stMainMenuPopover")).to_have_count(0)
    page.goto(f"{url}/durasi")
    expect(page.get_by_role("button", name=names[start])).to_be_visible()
    expect_scheme(page, other)


@pytest.mark.parametrize("path", ["", "rute?stops=10&fleet=2", "durasi", "cara-kerja"])
def test_tombol_tema_bisa_diklik_berkali_kali(page, url, path):
    page.emulate_media(color_scheme="light")
    page.goto(f"{url}/{path}")
    button = page.locator(".tema")
    for wanted in ["dark", "light", "dark", "light"]:
        button.click()
        expect_scheme(page, wanted)
    # Klik beruntun tanpa menunggu: jumlahnya ganjil, jadi berakhir di tema gelap.
    for _ in range(5):
        button.click()
    expect_scheme(page, "dark")
    expect(button).to_have_attribute("aria-label", "Mode terang")
    expect(page.locator(".tirai-tema")).to_have_count(0)


@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
def test_beranda_ikut_terang_dan_gelap(page, url, motion):
    page.emulate_media(color_scheme="dark", reduced_motion=motion)
    page.goto(url)
    expect(page.locator(".cerita.hidup")).to_be_attached()
    story, title = page.locator(".cerita"), page.locator(".pembuka h1")
    board = page.locator(".papan figure").first
    night, day = "rgb(11, 13, 17)", "rgb(238, 242, 247)"
    for sky, ink in [(day, "rgb(20, 22, 26)"), (night, "rgb(255, 255, 255)")]:
        page.locator(".tema").click()
        for part in (story, board):
            expect(part).to_have_css("background-color", sky)
        expect(title).to_have_css("color", ink)
        # Langit di dalam kanvas 3D ikut berganti. Sudut kiri atasnya selalu kosong.
        page.wait_for_function(
            """([color]) => {
              const host = [...document.querySelectorAll('.st-key-beranda *')]
                .find((node) => node.shadowRoot?.querySelector(".panggung"));
              const canvas = host.shadowRoot.querySelector(".panggung canvas");
              const copy = document.createElement("canvas");
              copy.width = copy.height = 1;
              const pen = copy.getContext("2d");
              return new Promise((done) => requestAnimationFrame(() => {
                pen.drawImage(canvas, 0, 0, 4, 4, 0, 0, 1, 1);
                const seen = pen.getImageData(0, 0, 1, 1).data;
                const wanted = color.match(/\\d+/g).map(Number);
                done(wanted.every((value, i) => Math.abs(value - seen[i]) < 6));
              }));
            }""",
            arg=[sky],
        )


@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
def test_setiap_bagian_terlihat_utuh_setelah_digulir(page, url, motion):
    page.emulate_media(reduced_motion=motion)
    page.goto(f"{url}/cara-kerja")
    for text in ["Memperkirakan durasi", "Seberapa akurat", "Memakai lewat API"]:
        part = page.get_by_role("heading", name=text)
        part.scroll_into_view_if_needed()
        expect(part).to_have_css("opacity", "1")
    expect(page.locator(".akurasi dd").first).to_have_text("2,8 menit")
    parts = '[data-testid="stMain"] :is(h2, h3, li, .akurasi > div)'
    page.wait_for_function(
        """(parts) => [...document.querySelectorAll(parts)]
          .every((node) => getComputedStyle(node).opacity === "1")""",
        arg=parts,
    )


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_kepala_tabel_terbaca_di_kedua_tema(page, url, theme):
    page.emulate_media(color_scheme=theme)
    page.goto(f"{url}/rute?stops=10&fleet=2")
    head = page.locator(".jadwal th").first
    expect(head).to_be_visible()
    contrast = head.evaluate(
        """(node) => {
          const light = (color) => {
            const parts = color.match(/[\\d.]+/g).slice(0, 3).map((value) => value / 255)
              .map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
            return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2];
          };
          const style = getComputedStyle(node);
          const pair = [light(style.color), light(style.backgroundColor)].sort((a, b) => b - a);
          return (pair[0] + 0.05) / (pair[1] + 0.05);
        }"""
    )
    assert contrast > 7


@pytest.mark.parametrize("width", [320, 390, 768, 1024])
def test_tombol_tema_tidak_menutupi_menu(page, url, width):
    page.set_viewport_size({"width": width, "height": 800})
    page.goto(f"{url}/cara-kerja")
    left = page.get_by_role("button", name="Mode gelap").bounding_box()["x"]
    edges = page.locator(
        '[data-testid="stTopNavLink"], [data-testid="stExpandSidebarButton"]'
    ).evaluate_all("(all) => all.map((node) => node.getBoundingClientRect().right)")
    assert edges
    assert max(edges) <= left


def test_beranda_bercerita_saat_digulir(page, url):
    page.goto(url)
    expect(page.locator(".cerita.hidup")).to_be_attached()
    page.get_by_text("Titik dibagi, lalu diurutkan").scroll_into_view_if_needed()
    expect(page.locator(".bab .terlihat").first).to_be_visible()
    page.get_by_role("button", name="6 kendaraan").click()
    expect(page.locator(".putusan")).to_contain_text("Dengan 6 kendaraan")
    expect(page.locator(".putusan.tampil")).to_be_attached()
    page.get_by_role("link", name="Susun rute saya").click()
    expect(page.get_by_role("heading", name="Susun rute armada", level=1)).to_be_visible()


def test_beranda_tanpa_animasi(page, url):
    page.emulate_media(reduced_motion="reduce")
    page.goto(url)
    expect(page.locator(".putusan")).to_contain_text("lebih cepat")
    hidden = page.locator(".muncul").evaluate_all(
        "nodes => nodes.filter((node) => getComputedStyle(node).opacity !== '1').length"
    )
    assert hidden == 0


def test_pemutar_menggerakkan_kendaraan(page, url):
    page.goto(f"{url}/rute")
    clock = page.locator(".kendali output")
    expect(page.locator(".titik")).to_have_count(50)
    # Perjalanan diputar sendiri setelah rutenya selesai digambar.
    page.get_by_role("button", name="Jeda").click()
    expect(page.locator(".kendaraan").first).to_be_visible()
    paused = clock.text_content()
    page.wait_for_timeout(600)
    expect(clock).to_have_text(paused)
    page.get_by_role("button", name="Putar").click()
    expect(clock).not_to_have_text(paused)


def test_mengikuti_satu_kendaraan(page, url):
    page.goto(f"{url}/rute")
    vehicle = page.get_by_role("button", name="Kendaraan 2", exact=True)
    vehicle.click()
    expect(vehicle).to_have_attribute("aria-pressed", "true")
    expect(page.get_by_role("button", name="Jeda")).to_be_visible()
    vehicle.click()
    expect(vehicle).to_have_attribute("aria-pressed", "false")


def test_klik_batang_memilih_jam(page, url):
    page.goto(f"{url}/durasi")
    result = page.locator(".angka strong")
    expect(result).to_have_attribute("aria-label", "1 jam 3 menit")
    page.get_by_role("button", name="Berangkat pukul 03.00").click()
    expect(result).to_have_attribute("aria-label", "29 menit")


def test_rekaman_pencarian_bisa_digeser(page, url):
    page.goto(f"{url}/cara-kerja")
    slider = page.get_by_role("slider", name="Langkah pencarian")
    slider.fill("0")
    expect(page.locator(".hemat")).to_contain_text("Susunan awal")
    slider.press("End")
    expect(page.locator(".hemat")).to_contain_text("lebih cepat daripada susunan awal")


def test_titik_di_peta_menampilkan_jam_tiba(page, url):
    page.goto(f"{url}/rute?stops=10&fleet=1")
    page.locator(".titik").last.click()
    expect(page.locator(".maplibregl-popup-content")).to_contain_text("tiba")


def test_rute_tetap_tampil_tanpa_peta_dasar(page, url):
    page.context.route("**/basemaps.cartocdn.com/**", lambda route: route.abort())
    page.goto(f"{url}/rute?stops=10")
    expect(page.locator(".titik")).to_have_count(10)


def test_klik_peta_memindahkan_tujuan(page, url):
    page.goto(f"{url}/durasi")
    expect(page.locator(".ujung")).to_have_count(2)
    before = page.locator(".angka strong").get_attribute("aria-label")
    page.locator(".maplibregl-canvas").click(position={"x": 250, "y": 300})
    expect(page.locator(".angka strong")).not_to_have_attribute("aria-label", before)
    expect(page.get_by_role("combobox", name="Tujuan")).to_have_value("Titik di peta")
    # Klik berikutnya memindahkan titik yang satunya.
    expect(page.get_by_role("radio", name="Jemput")).to_be_checked()


def test_pengaturan_dibaca_dari_tautan(page, url):
    page.goto(f"{url}/durasi?start=SoHo&trip_hour=4")
    expect(page.get_by_role("combobox", name="Jemput di")).to_have_value("SoHo")
    expect(page.get_by_role("slider", name="Jam berangkat")).to_have_attribute(
        "aria-valuetext", "04.00"
    )


@pytest.mark.parametrize("way", ["klik", "seret", "tempel"])
def test_tiga_cara_memasukkan_titik(page, url, way):
    open_own_stops(page, url)
    if way == "klik":
        file = {"name": "titik.csv", "mimeType": "text/csv", "buffer": CSV.encode()}
        page.locator(".kotak input").set_input_files(file)
    elif way == "seret":
        drop_or_paste(page, "drop", CSV, "titik.csv")
    else:
        drop_or_paste(page, "paste", CSV)
    expect(page.get_by_text("Ganti daftar")).to_be_visible()
    page.get_by_role("button", name="Susun rute").click()
    expect(page.get_by_label("2 dari 2", exact=True)).to_be_visible()

    page.get_by_role("button", name="Hapus daftar").click()
    expect(page.get_by_text("Masukkan daftar titik", exact=True)).to_be_visible()


def test_berkas_excel_dengan_muatan_dan_jam(page, url):
    book = io.BytesIO()
    rows = [("Gudang", 40.75, -73.99, None, None), ("Toko A", 40.76, -73.98, 3, "11.00")]
    rows += [("Toko B", 40.72, -74.0, 2, None), ("Toko C", 40.73, -73.98, 9, None)]
    columns = ["Nama", "Latitude", "Longitude", "Muatan", "Buka"]
    pd.DataFrame(rows, columns=columns).to_excel(book, index=False)
    kind = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

    open_own_stops(page, url)
    page.locator(".kotak input").set_input_files(
        {"name": "titik.xlsx", "mimeType": kind, "buffer": book.getvalue()}
    )
    expect(page.get_by_text("Ganti daftar")).to_be_visible()
    page.locator("summary", has_text="Aturan lain").click()
    capacity = page.get_by_role("textbox", name="Kapasitas muatan per kendaraan")
    capacity.fill("5")
    capacity.press("Enter")
    page.get_by_role("button", name="Susun rute").click()
    expect(page.get_by_label("2 dari 3", exact=True)).to_be_visible()
    expect(page.get_by_text("Toko C: muatannya melebihi kapasitas")).to_be_visible()


def test_nama_titik_tidak_menjadi_tautan_atau_gambar(page, url):
    names = [
        "<img src=x onerror=alert(1)> ![x](https://situs.test/a.png)",
        "[klik](www.situs.test)",
    ]
    rows = "\n".join(f"{name},40.76,-73.98,9" for name in names)
    rows += "\nToko B,40.72,-74.0,1\nToko C,40.73,-73.98,1"
    asked = []
    page.on("request", lambda request: asked.append(request.url))
    open_own_stops(page, url)
    drop_or_paste(page, "paste", f"nama,latitude,longitude,muatan\nGudang,40.75,-73.99,1\n{rows}")
    expect(page.get_by_text("Ganti daftar")).to_be_visible()
    page.locator("summary", has_text="Aturan lain").click()
    capacity = page.get_by_role("textbox", name="Kapasitas muatan per kendaraan")
    capacity.fill("5")
    capacity.press("Enter")
    page.get_by_role("button", name="Susun rute").click()
    warning = page.get_by_test_id("stAlert")
    expect(warning).to_contain_text("[klik](www")
    assert warning.locator("a, img").count() == 0
    assert not [address for address in asked if "situs.test" in address]


def test_mencari_alamat(page, url):
    page.goto(f"{url}/durasi")
    search = page.get_by_role("combobox", name="Atau cari alamat tujuan")
    search.press_sequentially("350 5th")
    expect(page.get_by_role("option")).to_have_text(["350 5 Avenue, New York, NY"])
    search.press("Enter")
    expect(page.get_by_role("combobox", name="Tujuan", exact=True)).to_have_value("Titik di peta")
    expect(page.locator(".angka strong")).not_to_have_attribute("aria-label", "1 jam 3 menit")


@pytest.mark.parametrize(
    ("button", "start"),
    [("Lembar sopir (PDF)", b"%PDF"), ("Excel", b"PK"), ("CSV", b"\xef\xbb\xbf")],
)
def test_unduhan_berisi_berkas_yang_benar(page, url, button, start):
    page.goto(f"{url}/rute?stops=10&fleet=2")
    with page.expect_download() as download:
        page.get_by_role("button", name=button, exact=True).click()
    assert Path(download.value.path()).read_bytes().startswith(start)


def test_berkas_yang_salah_dijelaskan(page, url):
    open_own_stops(page, url)
    drop_or_paste(page, "drop", "x", "foto.png")
    expect(page.locator(".galat")).to_contain_text("Pakai berkas Excel")
    drop_or_paste(page, "paste", "lat,lon\n40.75,-73.98\n-6.2,106.8")
    expect(page.get_by_text("baris 2 berada di luar New York City")).to_be_visible()


@pytest.mark.parametrize("path", ["/", "/rute", "/durasi", "/cara-kerja"])
def test_tidak_melebar_di_hp(page, url, path):
    page.set_viewport_size({"width": 320, "height": 700})
    page.goto(f"{url}{path}")
    expect(page.locator(".kaki")).to_be_visible()
    expect(page.locator('[data-test-script-state="notRunning"]')).to_be_attached()
    assert page.evaluate("document.documentElement.scrollWidth") == 320
    # Input asli slider Streamlit tidak terlihat, jadi letaknya tidak dihitung.
    overflow = page.evaluate(
        """() => [...document.querySelectorAll('[data-testid="stMainBlockContainer"] *')]
          .filter((node) => node.getBoundingClientRect().right > innerWidth + 1
            && !node.matches('input[type="range"]')
            && !node.closest('[data-testid="stDataFrame"], canvas, pre, svg, .maplibregl-map'))
          .map((node) => node.className)"""
    )
    assert overflow == []


# HP, tablet tegak, HP miring, dan laptop kecil.
SIZES = [(360, 740), (768, 1024), (844, 390), (1024, 768)]


def test_angka_dan_peta_muat_di_semua_ukuran(page, url):
    page.goto(f"{url}/rute")
    expect(page.locator(".titik")).to_have_count(50)
    for width, height in SIZES:
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_timeout(400)
        clipped = page.locator(".angka strong").evaluate_all(
            """(all) => all.filter((value) => {
              const edge = value.parentElement.getBoundingClientRect().right;
              return [...value.children].some((part) => part.getBoundingClientRect().right > edge);
            }).map((value) => value.getAttribute("aria-label"))"""
        )
        assert clipped == [], width
        assert page.evaluate(
            "document.querySelector('[data-testid=stMain]').scrollWidth <= innerWidth"
        ), width
        # Setelah layar berubah, semua titik tetap berada di dalam peta.
        frame = page.locator(".kanvas").bounding_box()
        for box in page.locator(".titik").evaluate_all(
            "(all) => all.map((dot) => dot.getBoundingClientRect().x)"
        ):
            assert frame["x"] - 1 <= box <= frame["x"] + frame["width"], width


def test_menu_lengkap_di_tablet(page, url):
    page.set_viewport_size({"width": 768, "height": 1024})
    page.goto(f"{url}/cara-kerja")
    expect(page.locator(".akurasi")).to_be_visible()
    for title in ["Beranda", "Rute armada", "Durasi perjalanan", "Cara kerja"]:
        expect(page.get_by_test_id("stTopNav").get_by_text(title, exact=True)).to_be_visible()
    menu = page.get_by_test_id("stMainMenu").bounding_box()
    assert menu["x"] + menu["width"] <= 768


def test_menu_dan_hasil_di_hp(page, url):
    page.set_viewport_size({"width": 375, "height": 760})
    page.goto(f"{url}/cara-kerja")
    theme = page.get_by_role("button", name="Mode gelap")
    expect(theme).to_be_visible()
    page.get_by_test_id("stExpandSidebarButton").click()
    expect(theme).to_be_hidden()
    page.get_by_test_id("stSidebar").get_by_text("Rute armada", exact=True).click()
    expect(page.get_by_test_id("stSidebar")).to_have_attribute("data-collapsed", "true")
    expect(page.locator(".titik")).to_have_count(50)

    # Hasil ada di bawah pengaturan, jadi layar dibawa ke sana setelah tombolnya ditekan.
    page.get_by_role("button", name="Susun rute", exact=True).click()
    page.wait_for_function(
        """() => {
          const hosts = [...document.querySelectorAll("*")].filter((node) => node.shadowRoot);
          const card = hosts.map((node) => node.shadowRoot.querySelector(".angka")).find(Boolean);
          return card && card.getBoundingClientRect().top < 200;
        }"""
    )


@pytest.fixture
def phone(chrome):
    """HP sungguhan bagi halaman: layar sentuh, tanpa mouse."""
    context = chrome.new_context(
        viewport={"width": 390, "height": 760}, has_touch=True, is_mobile=True
    )
    tab = context.new_page()
    tab.set_default_timeout(WAIT)
    context.route("**/basemaps.cartocdn.com/**", lambda route: route.fulfill(json=BLANK_MAP))
    context.route("**/router.project-osrm.org/**", lambda route: route.abort())
    errors = []
    tab.on("pageerror", lambda error: errors.append(str(error)))
    yield tab
    context.close()
    assert not errors


def swipe(tab, target, start, end):
    """Menggeser jari di atas sebuah elemen. Letaknya bagian dari lebar elemen, 0 sampai 1."""
    box = target.bounding_box()
    y = box["y"] + box["height"] * 0.6
    touch = tab.context.new_cdp_session(tab)
    for step in range(9):
        x = box["x"] + box["width"] * (start + (end - start) * step / 8)
        kind = "touchMove" if step else "touchStart"
        touch.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [{"x": x, "y": y}]})
    return lambda: touch.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})


def test_rute_di_hp_baru_bergerak_saat_terlihat(phone, url):
    phone.goto(f"{url}/rute?stops=10&fleet=2")
    expect(phone.locator(".titik")).to_have_count(10)
    clock, figure = phone.locator(".kendali output"), phone.locator(".angka strong").first
    phone.wait_for_timeout(2500)  # lebih lama daripada gerakan pembukanya
    expect(clock).to_have_text("09.00")
    expect(phone.locator(".peta.menunggu")).to_be_attached()
    expect(figure.locator(".digit")).to_have_count(0)
    phone.locator(".angka").scroll_into_view_if_needed()
    expect(figure.locator(".digit").first).to_be_visible()
    phone.locator(".kanvas").scroll_into_view_if_needed()
    expect(phone.locator(".peta.menunggu")).to_have_count(0)
    expect(clock).not_to_have_text("09.00")
    expect(phone.get_by_text("Ketuk nama kendaraan")).to_be_visible()


def test_menggeser_jari_di_grafik_memilih_jam(phone, url):
    phone.goto(f"{url}/durasi")
    chart = phone.locator('.grafik[data-jenis="jam"]')
    chart.scroll_into_view_if_needed()
    release = swipe(phone, chart, 0.7, 3.5 / 24)
    expect(chart.locator(".disentuh output")).to_have_css("opacity", "1")
    release()
    chosen = chart.locator('[aria-pressed="true"]')
    expect(chosen).to_have_attribute("aria-label", "Berangkat pukul 03.00, 29 menit")
    expect(chart.locator(".disentuh")).to_have_count(0)


def test_beranda_di_hp(phone, url):
    phone.goto(url)
    expect(phone.locator(".cerita.hidup")).to_be_attached()
    expect(phone.get_by_text("Geser ke samping untuk memutar kotanya.")).to_be_visible()
    expect(phone.get_by_text("Seret berkas CSV-nya")).to_be_hidden()
    # Jari yang bergerak ke samping memutar kota, bukan menggulir halaman.
    canvas = phone.locator(".panggung canvas")
    phone.wait_for_timeout(3000)
    before = canvas.screenshot()
    release = swipe(phone, canvas, 0.2, 0.8)
    phone.wait_for_timeout(500)
    after = canvas.screenshot()
    release()
    shots = [Image.open(io.BytesIO(shot)).convert("L") for shot in (before, after)]
    changed = sum(ImageChops.difference(*shots).histogram()[40:])
    assert changed > 0.05 * shots[0].width * shots[0].height
    # Kedua cara berpacu berdampingan dan terlihat bersamaan.
    boards = phone.locator(".papan figure")
    boards.first.scroll_into_view_if_needed()
    left, right = boards.nth(0).bounding_box(), boards.nth(1).bounding_box()
    assert left["y"] == right["y"]
    assert left["x"] + left["width"] <= right["x"]
    assert left["height"] < 760 - 60
