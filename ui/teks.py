"""Teks dari pengguna yang ditampilkan lewat komponen Markdown Streamlit."""

import re

# Karakter tanpa lebar. Memutus pola alamat web supaya tidak otomatis menjadi tautan.
JOINER = "\u2060"


def plain(text: str) -> str:
    """Menampilkan teks apa adanya.

    Tanpa ini, nama titik di berkas kiriman orang lain bisa berubah menjadi tautan
    atau memuat gambar dari situs luar.
    """
    text = re.sub(r"(?i)(?=://|@)|(?<=www)(?=\.)", JOINER, text)
    return re.sub(r"([!-/:-@\[-`{-~])", r"\\\1", text)
