"""Mencari koordinat dari alamat lewat NYC GeoSearch, layanan gratis milik kota New York."""

import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import BoundedSemaphore
from typing import NamedTuple
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from planner.errors import BusyError, PlannerError
from planner.geo import in_service_area

SERVICE = "https://geosearch.planninglabs.nyc/v2/search"
TIMEOUT = 8  # detik
MIN_CONFIDENCE = 0.6

# Layanannya gratis dan dipakai bersama. Terlalu banyak permintaan bisa membuat server ini diblokir.
MAX_LISTS = 2
MAX_WAIT = 25  # detik
_lists = BoundedSemaphore(MAX_LISTS)


class Address(NamedTuple):
    label: str
    latitude: float
    longitude: float


def _ask(text: str) -> dict:
    with urlopen(f"{SERVICE}?{urlencode({'text': text, 'size': 1})}", timeout=TIMEOUT) as reply:
        return json.load(reply)


@lru_cache(maxsize=2000)
def find(text: str) -> Address | None:
    """Alamat yang paling cocok, atau None bila tidak ditemukan di New York City."""
    try:
        features = _ask(text)["features"]
    except (URLError, TimeoutError, ValueError, KeyError) as error:
        raise PlannerError(
            "Layanan pencarian alamat sedang tidak bisa dihubungi. "
            "Coba lagi, atau isi latitude dan longitude langsung."
        ) from error
    if not features:
        return None
    longitude, latitude = features[0]["geometry"]["coordinates"]
    details = features[0]["properties"]
    # Kecocokan rendah berarti layanan hanya menebak, misalnya jalan lain yang namanya mirip.
    if details.get("confidence", 1) < MIN_CONFIDENCE or not in_service_area(latitude, longitude):
        return None
    return Address(details.get("label", text), latitude, longitude)


def find_all(texts: list[str]) -> list[Address | None]:
    """Mencari banyak alamat sekaligus, enam permintaan bersamaan untuk setiap daftar."""
    if not _lists.acquire(timeout=MAX_WAIT):
        raise BusyError("Sedang banyak yang mencari alamat. Coba lagi sebentar lagi.")
    try:
        with ThreadPoolExecutor(6) as workers:
            return list(workers.map(find, texts))
    finally:
        _lists.release()
