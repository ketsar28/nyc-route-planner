"""Gaya halaman, kepala halaman, dan kaki halaman."""

from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path

import streamlit as st

REPO = "https://github.com/ketsar28/nyc-route-planner"
STYLE = Path(__file__).parent / "gaya.css"
WIB = timezone(timedelta(hours=7))


def load_style() -> None:
    st.html(STYLE)


def page_header(title: str, lead: str) -> None:
    st.html(f'<header class="kepala"><h1>{escape(title)}</h1><p>{escape(lead)}</p></header>')


def footer() -> None:
    # Dihitung setiap halaman dibuka, jadi tahunnya berganti sendiri tanpa rilis baru.
    year = datetime.now(WIB).year
    st.html(
        f"""<footer class="kaki">
        <span>© {year} Muhammad Ketsar Ali Abi Wahid</span>
        <span><a href="{REPO}" target="_blank" rel="noopener">Kode sumber di GitHub</a></span>
        </footer>"""
    )
