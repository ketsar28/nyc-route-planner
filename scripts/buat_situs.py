"""Membuat halaman pengenalan statis untuk mesin pencari, dalam dua bahasa.

Streamlit mengirim halaman kosong ke mesin pencari, sehingga isi aplikasinya sulit
ditemukan. Halaman ini berisi teks biasa, cepat dibuka, dan mengarah ke aplikasi.

    python scripts/buat_situs.py            # hasilnya di situs/hasil/

GitHub Actions menjalankannya pada setiap push. Hanya memakai pustaka bawaan Python.
"""

import json
import math
import shutil
from datetime import date
from html import escape
from itertools import pairwise
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent.parent
SOURCE, OUTPUT = ROOT / "situs", ROOT / "situs" / "hasil"
SITE = "https://ketsar28.github.io/nyc-route-planner/"
APP = "https://nyc-route-planner.streamlit.app"
REPO = "https://github.com/ketsar28/nyc-route-planner"
FLEET = "4"
COLORS = ("#338ced", "#e76624", "#00a888", "#e24d8b")
MARGIN = 420  # meter di sekeliling rute


def to_drawing(flat: list[int]) -> list[tuple[int, int]]:
    """Pasangan meter timur dan utara menjadi titik gambar, dengan utara di atas."""
    return [(x, -y) for x, y in zip(flat[::2], flat[1::2], strict=True)]


def draw_plan(name: str, plan: dict) -> tuple[str, dict, list]:
    """Gambar SVG satu rencana beserta waktu tiap kendaraan di sepanjang garisnya."""
    lines, dots, cars, times, corners = [], [], [], [], []
    for route, color in zip(plan["rute"], COLORS, strict=True):
        points, clock, share, traveled = [], [], [], 0.0
        for leg in route["ruas"]:
            path = to_drawing(leg["jalur"])
            clock.append(leg["dari"])
            share.append(traveled)
            traveled += sum(math.dist(start, end) for start, end in pairwise(path))
            clock.append(leg["sampai"])
            share.append(traveled)
            points += path[1:] if points else path
            dots.append(
                f'<circle class="titik" r="85" cx="{path[-1][0]}" cy="{path[-1][1]}" '
                f'data-tiba="{leg["sampai"]}"/>'
            )
        dots.pop()  # ruas terakhir berakhir di depot
        times.append({"waktu": clock, "bagian": [round(value / traveled, 4) for value in share]})
        path = "M" + "L".join(f"{x} {y}" for x, y in points)
        lines.append(f'<path class="rute" pathLength="1" stroke="{color}" d="{path}"/>')
        x, y = points[0]
        cars.append(f'<circle class="mobil" r="230" fill="{color}" cx="{x}" cy="{y}"/>')
        corners += points
    x, y = corners[0]
    depot = f'<rect class="depot" x="{x - 170}" y="{y - 170}" width="340" height="340" rx="70"/>'
    hidden = " hidden" if name == "manual" else ""
    drawing = "".join([*lines, *dots, depot, *cars])
    return f'<g data-rencana="{name}"{hidden}>{drawing}</g>', times, corners


def length_text(seconds: int, language: str) -> str:
    hours, minutes = divmod(round(seconds / 60), 60)
    return f"{hours} jam {minutes} menit" if language == "id" else f"{hours} h {minutes} min"


def number(value: float, digits: int, language: str) -> str:
    text = f"{value:,.{digits}f}"
    return text.translate(str.maketrans(",.", ".,")) if language == "id" else text


def webp_size(path: Path) -> tuple[int, int]:
    """Ukuran gambar WebP biasa, dibaca dari kepala berkasnya."""
    head = path.read_bytes()[:30]
    if head[12:16] != b"VP8 ":
        raise ValueError(f"{path.name} bukan WebP biasa")
    return (
        int.from_bytes(head[26:28], "little") & 0x3FFF,
        int.from_bytes(head[28:30], "little") & 0x3FFF,
    )


def structured_data(text: dict, address: str, language: str) -> str:
    """Keterangan untuk mesin pencari menurut schema.org."""
    app = {
        "@type": "WebApplication",
        "name": "NYC Route Planner",
        "url": APP,
        "description": text["uraian"],
        "applicationCategory": "BusinessApplication",
        "operatingSystem": "Any",
        "inLanguage": "id",
        "isAccessibleForFree": True,
        "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
        "image": f"{SITE}bagikan-{language}.png",
        "author": {"@type": "Person", "name": "Muhammad Ketsar Ali Abi Wahid"},
        "areaServed": {"@type": "City", "name": "New York City"},
    }
    questions = [
        {
            "@type": "Question",
            "name": question,
            "acceptedAnswer": {"@type": "Answer", "text": answer},
        }
        for question, answer in text["tanya"]
    ]
    faq = {"@type": "FAQPage", "url": address, "inLanguage": language, "mainEntity": questions}
    content = {"@context": "https://schema.org", "@graph": [app, faq]}
    return json.dumps(content, ensure_ascii=False).replace("</", "<\\/")


def build_page(language: str, texts: dict, plans: dict, accuracy: dict) -> str:
    text, other = texts[language], "en" if language == "id" else "id"
    address, root = SITE + text["alamat"], "../" if text["alamat"] else ""
    drawings, moves, corners = [], {}, []
    for name in ("manual", "perencana"):
        drawing, times, used = draw_plan(name, plans[name])
        drawings.append(drawing)
        corners += used
        duration = length_text(plans[name]["selesai"], language)
        moves[name] = {
            "selesai": plans[name]["selesai"],
            "teks": Template(text["selesai"]).substitute(waktu=duration),
            "rute": times,
        }
    left, top = (min(point[axis] for point in corners) - MARGIN for axis in (0, 1))
    right, bottom = (max(point[axis] for point in corners) + MARGIN for axis in (0, 1))
    facts = {
        "mae": number(accuracy["mae_minutes"], 1, language),
        "uji": number(accuracy["test_trips"], 0, language),
        "rentang": number(100 * accuracy["inside_range"], 0, language),
    }
    sizes = {name: webp_size(ROOT / "docs" / "gambar" / f"{name}.webp") for name in IMAGES}
    values = {key: escape(value) for key, value in text.items() if isinstance(value, str)}
    values |= {
        "bahasa": language,
        "bahasa_lain": other,
        "lokal": "id_ID" if language == "id" else "en_US",
        "kanonik": address,
        "alamat_lain": SITE + texts[other]["alamat"],
        "situs": SITE,
        "akar": root,
        "aplikasi": APP,
        "repo": REPO,
        "gaya": (SOURCE / "gaya.css")
        .read_text(encoding="utf-8")
        .replace("ARCHIVO", f"{root}archivo.woff2"),
        "skrip": (SOURCE / "gerak.js").read_text(encoding="utf-8"),
        "data_terstruktur": structured_data(text, address, language),
        "kotak": f"{left} {top} {right - left} {bottom - top}",
        "gambar": "".join(drawings),
        "waktu": json.dumps(moves, ensure_ascii=False, separators=(",", ":")),
        "selesai_perencana": moves["perencana"]["teks"],
        "langkah": "".join(
            f"<li><b>{escape(title)}</b>{escape(body)}</li>" for title, body in text["langkah"]
        ),
        "angka": "".join(
            f"<div><dt>{escape(label)}</dt><dd>{escape(Template(value).substitute(facts))}</dd></div>"
            for value, label in text["angka"]
        ),
        "tanya": "".join(
            f"<details><summary>{escape(question)}</summary><p>{escape(answer)}</p></details>"
            for question, answer in text["tanya"]
        ),
    }
    for name, (width, height) in sizes.items():
        values |= {f"lebar_{name}": width, f"tinggi_{name}": height}
    return Template((SOURCE / "templat.html").read_text(encoding="utf-8")).substitute(values)


def site_map(texts: dict) -> str:
    links = "".join(
        f'<xhtml:link rel="alternate" hreflang="{language}" href="{SITE}{text["alamat"]}"/>'
        for language, text in texts.items()
    )
    pages = "".join(
        f"<url><loc>{SITE}{text['alamat']}</loc><lastmod>{date.today()}</lastmod>{links}</url>"
        for text in texts.values()
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" '
        f'xmlns:xhtml="http://www.w3.org/1999/xhtml">{pages}</urlset>\n'
    )


IMAGES = ("rute", "durasi")


def main() -> None:
    texts = json.loads((SOURCE / "teks.json").read_text(encoding="utf-8"))
    plans = json.loads((ROOT / "static" / "beranda.json").read_text(encoding="utf-8"))
    accuracy = json.loads((ROOT / "artifacts" / "akurasi_model.json").read_text(encoding="utf-8"))

    shutil.rmtree(OUTPUT, ignore_errors=True)
    for language, text in texts.items():
        folder = OUTPUT / text["alamat"]
        folder.mkdir(parents=True, exist_ok=True)
        page = build_page(language, texts, plans["armada"][FLEET], accuracy)
        (folder / "index.html").write_text(page, encoding="utf-8")
        print(f"{folder / 'index.html'}: {len(page.encode()) / 1000:.0f} KB")
    (OUTPUT / "sitemap.xml").write_text(site_map(texts), encoding="utf-8")
    for name in ("archivo.woff2", "logo.svg", "nama.svg"):
        shutil.copy(ROOT / "static" / name, OUTPUT)
    for name in IMAGES:
        shutil.copy(ROOT / "docs" / "gambar" / f"{name}.webp", OUTPUT)
    # Gambar untuk dibagikan, dan berkas verifikasi mesin pencari bila ada.
    shutil.copytree(SOURCE / "publik", OUTPUT, dirs_exist_ok=True)


if __name__ == "__main__":
    main()
