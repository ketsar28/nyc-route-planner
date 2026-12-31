"""Tombol tema di menu atas. Skripnya juga menutup menu HP setelah halamannya dipilih."""

from ui.komponen import component

_BAR = component("bilah")


def top_bar() -> None:
    _BAR(key="bilah")
