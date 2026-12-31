"""Bagian yang ada di semua halaman: tombol tema di menu atas dan gerakan saat digulir."""

from ui.komponen import component

_BAR = component("bilah")
_MOTION = component("gerak")


def top_bar() -> None:
    _BAR(key="bilah")
    _MOTION(key="gerak")
