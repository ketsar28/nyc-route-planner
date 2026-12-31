"""Gaya halaman, menu atas, kepala halaman, dan kaki halaman."""

from html import escape
from pathlib import Path

import streamlit as st

from ui.komponen import component

REPO = "https://github.com/ketsar28/nyc-route-planner"
STYLE = Path(__file__).parent / "gaya.css"
_BAR = component("bilah")


def load_style() -> None:
    st.html(STYLE)
    _BAR(key="bilah")


def page_header(title: str, lead: str) -> None:
    st.html(f'<header class="kepala"><h1>{escape(title)}</h1><p>{escape(lead)}</p></header>')


def footer() -> None:
    st.html(
        f"""<footer class="kaki">
        <span>Muhammad Ketsar Ali Abi Wahid</span>
        <span><a href="{REPO}" target="_blank" rel="noopener">Kode sumber di GitHub</a></span>
        </footer>"""
    )
