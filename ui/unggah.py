"""Kotak unggah: klik, seret ke mana saja di halaman, atau tempel dengan Ctrl+V."""

from collections.abc import Callable
from pathlib import Path

import streamlit as st

FOLDER = Path(__file__).parent / "komponen"

_UPLOAD = st.components.v2.component(
    "kotak_unggah",
    html="""
<label class="kotak" tabindex="0">
  <input type="file" accept=".csv,.tsv,.txt,.xlsx,text/csv,text/plain" tabindex="-1">
  <b></b>
  <span>Klik untuk memilih berkas, seret ke mana saja di halaman ini, atau tekan Ctrl+V.</span>
  <span class="galat" role="alert" hidden></span>
</label>
""",
    css=(FOLDER / "unggah.css").read_text(encoding="utf-8"),
    js=(FOLDER / "unggah.js").read_text(encoding="utf-8"),
)


def upload_box(title: str, on_load: Callable[[], None], key: str) -> None:
    """Mengirim isi baru lewat st.session_state[key].loaded.

    Berkas teks dikirim sebagai "text", berkas Excel sebagai "workbook" dalam base64.
    """
    _UPLOAD(key=key, data={"title": title}, on_loaded_change=on_load)
