"""Kotak unggah: klik, seret ke mana saja di halaman, atau tempel dengan Ctrl+V."""

from collections.abc import Callable

from ui.komponen import component

_UPLOAD = component("unggah")


def upload_box(title: str, on_load: Callable[[], None], key: str) -> None:
    """Mengirim isi baru lewat st.session_state[key].loaded.

    Berkas teks dikirim sebagai "text", berkas Excel sebagai "workbook" dalam base64.
    """
    _UPLOAD(key=key, data={"title": title}, on_loaded_change=on_load)
