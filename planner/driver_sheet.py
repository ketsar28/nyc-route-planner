"""Lembar sopir: PDF satu halaman atau lebih per kendaraan, lengkap dengan kode QR rute."""

import io

import numpy as np
import pandas as pd
import segno
from fpdf import FPDF
from fpdf.enums import TableBordersLayout

from planner.export import duration_text, maps_links
from planner.optimizer import Plan
from planner.predictor import ARTIFACTS

FONT = "Archivo"
MARGIN = 14  # mm
QR_SIZE = 30  # mm


def driver_sheets(plan: Plan, table: pd.DataFrame, points: np.ndarray, subtitle: str) -> bytes:
    """Semua kendaraan dalam satu berkas, tiap kendaraan mulai di halaman baru."""
    pdf = FPDF(format="A4")
    pdf.set_margin(MARGIN)
    pdf.set_auto_page_break(True, MARGIN)
    pdf.add_font(FONT, "", ARTIFACTS / "huruf" / "archivo-biasa.ttf")
    pdf.add_font(FONT, "B", ARTIFACTS / "huruf" / "archivo-tebal.ttf")
    pdf.set_title("Lembar sopir")

    for route in plan.routes:
        pdf.add_page()
        pdf.set_font(FONT, "B", 22)
        pdf.cell(text=f"Kendaraan {route.vehicle + 1}", new_x="LMARGIN", new_y="NEXT", h=11)
        pdf.set_font(FONT, "", 10.5)
        summary = (
            f"{len(route.visits)} titik, {duration_text(route.duration)} sampai kembali ke depot"
        )
        pdf.multi_cell(0, 5.5, f"{subtitle}\n{summary}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)
        _codes(pdf, maps_links(route, points))
        _schedule(pdf, table[table["Kendaraan"] == route.vehicle + 1])
    return bytes(pdf.output())


def _codes(pdf: FPDF, links: list[str]) -> None:
    """Kode QR ke Google Maps. Rute panjang terbagi menjadi beberapa kode."""
    per_row = int(pdf.epw // (QR_SIZE + 8))
    for first in range(0, len(links), per_row):
        top = pdf.get_y()
        for column, link in enumerate(links[first : first + per_row]):
            left = pdf.l_margin + column * (QR_SIZE + 8)
            picture = io.BytesIO()
            segno.make(link, error="l").save(picture, kind="png", scale=6, border=1)
            pdf.image(picture, left, top, QR_SIZE, QR_SIZE, link=link)
            pdf.set_xy(left, top + QR_SIZE + 0.5)
            pdf.set_font(FONT, "", 8.5)
            part = f"Rute bagian {first + column + 1}" if len(links) > 1 else "Rute di Google Maps"
            pdf.cell(QR_SIZE, 4, part, align="C")
        pdf.set_xy(pdf.l_margin, top + QR_SIZE + 8)


def _schedule(pdf: FPDF, rows: pd.DataFrame) -> None:
    with_load = rows["Muatan"].notna().any()
    heads = ["No", "Titik", "Tiba", "Selesai", *(["Muatan"] if with_load else []), "Diterima"]
    widths = (8, 80, 15, 17, *((17,) if with_load else ()), 32)
    pdf.set_font(FONT, "", 10)
    with pdf.table(
        col_widths=widths,
        line_height=6.2,
        padding=1,
        borders_layout=TableBordersLayout.HORIZONTAL_LINES,
        text_align="LEFT",
    ) as page:
        page.row(heads)
        for item in rows.to_dict("records"):
            load = [] if not with_load else [_text(item["Muatan"])]
            page.row([str(item["Urutan"]), item["Titik"], item["Tiba"], item["Selesai"], *load, ""])


def _text(value) -> str:
    return "" if value is None or pd.isna(value) else f"{int(value)}"
