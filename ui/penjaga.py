"""Memeriksa kiriman dari browser. Isinya bisa dipalsukan, jadi tidak pernah langsung dipercaya."""

from math import isfinite

import streamlit as st

from planner.addresses import Address, find_all
from planner.limits import Quota

# Satu pencarian teliti memakan 8 detik. Dengan jatah ini, satu alamat internet paling banyak
# memakai satu dari dua tempat pencarian, jadi pengunjung lain tetap terlayani.
_searches = Quota(40, 300)
_addresses = Quota(500, 600)


def visitor() -> str | None:
    """Alamat internet pengunjung, diisi Nginx. Kosong bila aplikasi dibuka tanpa Nginx."""
    return st.context.headers.get("X-Real-IP")


def count_search() -> None:
    if address := visitor():
        _searches.take(address)


def find_addresses(texts: list[str]) -> list[Address | None]:
    """Seperti find_all, tetapi jumlahnya dijatah per pengunjung."""
    if address := visitor():
        _addresses.take(address, len(texts))
    return find_all(texts)


def picked_point(value) -> tuple[float, float] | None:
    """Koordinat dari komponen peta atau kotak alamat. None bila isinya bukan koordinat."""
    try:
        latitude, longitude = float(value["latitude"]), float(value["longitude"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not (isfinite(latitude) and isfinite(longitude)):
        return None
    return (latitude, longitude) if abs(latitude) <= 90 and abs(longitude) <= 180 else None
