"""Daftar titik pengantaran: contoh dari data taksi atau dari berkas pengguna."""

import io
import re
from pathlib import Path

import pandas as pd

from planner.errors import PlannerError
from planner.geo import in_service_area
from planner.predictor import ARTIFACTS

MIN_STOPS, MAX_STOPS = 2, 100

NAME_COLUMNS = ("nama", "name", "pelanggan", "customer", "alamat", "address", "label")
LAT_COLUMNS = ("latitude", "lat", "lintang")
LON_COLUMNS = ("longitude", "lon", "lng", "long", "bujur")


def load_pool(path: Path = ARTIFACTS / "customer_pool.parquet") -> pd.DataFrame:
    """Titik jemput taksi asli yang berada di wilayah New York City."""
    pool = pd.read_parquet(path)
    return pool[in_service_area(pool["latitude"], pool["longitude"])].reset_index(drop=True)


def sample_stops(pool: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    """Contoh pelanggan acak. Seed yang sama selalu memberi titik yang sama."""
    picked = pool.sample(count, random_state=seed).reset_index(drop=True)
    picked.insert(0, "name", [f"Pelanggan {i}" for i in range(1, count + 1)])
    return picked


def _find(columns: dict[str, str], options: tuple[str, ...]) -> str | None:
    return next((columns[name] for name in options if name in columns), None)


def _read_table(text: str) -> pd.DataFrame:
    try:
        return pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as error:
        raise PlannerError("Isi berkas tidak terbaca sebagai tabel CSV.") from error


def _read_plain_pairs(text: str) -> pd.DataFrame | None:
    """Baris "lat, lon" tanpa judul kolom, seperti hasil salin dari Google Maps."""
    number = r"[-+]?\d+(?:\.\d+)?"
    pattern = re.compile(rf"^(?:(.*?)[,;\t]\s*)?({number})\s*[,;\t]\s*({number})\s*$")
    matches = [pattern.match(line.strip()) for line in text.splitlines() if line.strip()]
    if not matches or not all(matches):
        return None
    rows = [(m[1] or "", m[2], m[3]) for m in matches]
    return pd.DataFrame(rows, columns=["name", "latitude", "longitude"])


def parse_stops(text: str) -> pd.DataFrame:
    """Membaca CSV atau teks tempelan menjadi kolom name, latitude, longitude."""
    text = text.lstrip("\ufeff").strip()
    if not text:
        raise PlannerError("Berkasnya kosong.")

    table = _read_plain_pairs(text)
    if table is None:
        raw = _read_table(text)
        columns = {str(name).strip().lower(): name for name in raw.columns}
        lat, lon = _find(columns, LAT_COLUMNS), _find(columns, LON_COLUMNS)
        if lat is None or lon is None:
            raise PlannerError("Kolom latitude dan longitude tidak ditemukan.")
        name = _find(columns, NAME_COLUMNS)
        table = pd.DataFrame(
            {
                "name": raw[name] if name is not None else "",
                "latitude": raw[lat],
                "longitude": raw[lon],
            }
        )
    return clean_stops(table)


def clean_stops(table: pd.DataFrame) -> pd.DataFrame:
    """Merapikan daftar titik dan menolak isi yang tidak bisa dipakai."""
    table = table[["name", "latitude", "longitude"]].copy()
    for column in ("latitude", "longitude"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table = table[~(table["latitude"].isna() & table["longitude"].isna())].reset_index(drop=True)

    broken = table.index[table[["latitude", "longitude"]].isna().any(axis=1)]
    if len(broken):
        raise PlannerError(f"Koordinat di baris {_rows(broken)} bukan angka.")
    outside = table.index[~in_service_area(table["latitude"], table["longitude"])]
    if len(outside):
        raise PlannerError(f"Titik di baris {_rows(outside)} berada di luar New York City.")
    if not MIN_STOPS <= len(table) <= MAX_STOPS:
        raise PlannerError(
            f"Jumlah titik harus {MIN_STOPS} sampai {MAX_STOPS}. Daftar ini berisi {len(table)}."
        )

    names = table["name"].fillna("").astype(str).str.strip().str.slice(0, 80)
    fallback = pd.Series([f"Titik {i}" for i in range(1, len(table) + 1)])
    table["name"] = names.where(names != "", fallback)
    return table


def _rows(index: pd.Index) -> str:
    shown = ", ".join(str(i + 1) for i in index[:5])
    return f"{shown}, dan lainnya" if len(index) > 5 else shown
