"""Daftar titik pengantaran: contoh dari data taksi atau dari berkas pengguna."""

import io
import re
import zipfile
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from planner.addresses import Address
from planner.errors import PlannerError
from planner.geo import in_service_area
from planner.predictor import ARTIFACTS

MIN_STOPS, MAX_STOPS = 2, 100
MAX_LOAD = 1_000_000

# Batas ini diperiksa di server, karena pemeriksaan di browser bisa dilewati.
MAX_SIZE = 200_000  # huruf untuk teks, byte untuk Excel
MAX_LINE = 2_000  # huruf dalam satu baris teks
MAX_UNPACKED = 5_000_000  # byte, isi berkas Excel setelah dibuka

NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")

# Nama kolom yang dikenali, dalam bahasa Indonesia dan Inggris.
COLUMNS = {
    "name": ("nama", "name", "pelanggan", "customer", "alamat", "address", "label"),
    "latitude": ("latitude", "lat", "lintang"),
    "longitude": ("longitude", "lon", "lng", "long", "bujur"),
    "load": ("muatan", "load", "jumlah", "berat"),
    "opens": ("buka", "opens", "mulai", "jam buka"),
    "closes": ("tutup", "closes", "sampai", "jam tutup"),
}
ADDRESS_COLUMNS = ("alamat", "address")

# Fungsi yang mengubah daftar alamat menjadi koordinat, misalnya planner.addresses.find_all.
Locate = Callable[[list[str]], list[Address | None]]


# Huruf tak terlihat: kode kendali merusak berkas Excel, dan pembalik arah tulisan
# bisa membuat nama tampil berbeda dari isinya.
HIDDEN = re.compile(
    "[\x00-\x1f\x7f-\x9f\u200e\u200f\u2028-\u202e\u2066-\u2069\ud800-\udfff\ufffe\uffff]+"
)


def clean_name(text: str) -> str:
    """Nama satu baris tanpa huruf tak terlihat, paling panjang 80 huruf."""
    return HIDDEN.sub(" ", text).strip()[:80]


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
    header, *lines = text.splitlines()
    separator = next((mark for mark in "\t;," if mark in header), None)
    if separator is None:  # satu kolom saja, misalnya daftar alamat yang mengandung koma
        return pd.DataFrame({header: [line.strip().strip('"') for line in lines if line.strip()]})
    try:
        return pd.read_csv(io.StringIO(text), sep=separator, dtype=str, index_col=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as error:
        raise PlannerError("Isi berkas tidak terbaca sebagai tabel CSV.") from error


def _read_plain_pairs(text: str) -> pd.DataFrame | None:
    """Baris "lat, lon" tanpa judul kolom, seperti hasil salin dari Google Maps."""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        # Tab hanya pemisah bila tidak ada koma atau titik koma.
        fields = re.split("[,;]", line) if re.search("[,;]", line) else line.split("\t")
        *name, latitude, longitude = ["", *(field.strip() for field in fields)]
        if not (NUMBER.fullmatch(latitude) and NUMBER.fullmatch(longitude)):
            return None
        rows.append((", ".join(filter(None, name)), latitude, longitude))
    return pd.DataFrame(rows, columns=["name", "latitude", "longitude"])


def parse_stops(text: str, locate: Locate | None = None) -> pd.DataFrame:
    """Membaca CSV atau teks tempelan menjadi daftar titik yang rapi."""
    if len(text) > MAX_SIZE:
        raise PlannerError("Isinya terlalu panjang. Batasnya 200 KB.")
    text = text.lstrip("\ufeff").strip()
    if not text:
        raise PlannerError("Berkasnya kosong.")
    if max(map(len, text.splitlines())) > MAX_LINE:
        raise PlannerError("Ada baris yang terlalu panjang. Pastikan berkasnya berupa CSV.")
    table = _read_plain_pairs(text)
    return clean_stops(_pick_columns(_read_table(text), locate) if table is None else table)


def parse_workbook(content: bytes, locate: Locate | None = None) -> pd.DataFrame:
    """Membaca lembar pertama berkas Excel (.xlsx)."""
    if len(content) > MAX_SIZE:
        raise PlannerError("Berkasnya terlalu besar. Batasnya 200 KB.")
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            # Berkas Excel adalah arsip terkompresi, jadi ukuran aslinya diperiksa dulu.
            if sum(item.file_size for item in archive.infolist()) > MAX_UNPACKED:
                raise PlannerError("Isi berkas Excel terlalu besar.")
        raw = pd.read_excel(
            io.BytesIO(content), dtype=object, nrows=MAX_STOPS + 1, engine="openpyxl"
        )
    except PlannerError:
        raise
    except zipfile.BadZipFile as error:
        raise PlannerError(
            "Berkas Excel tidak bisa dibuka. Pastikan formatnya .xlsx dan tanpa kata sandi."
        ) from error
    except (KeyError, ValueError, OSError, SyntaxError) as error:
        raise PlannerError("Isi berkas Excel tidak terbaca sebagai tabel.") from error
    text = raw.map(lambda value: None if pd.isna(value) else str(value).strip())
    return clean_stops(_pick_columns(text, locate))


def _pick_columns(raw: pd.DataFrame, locate: Locate | None) -> pd.DataFrame:
    columns = {str(name).strip().lower(): name for name in raw.columns}
    found = {field: _find(columns, names) for field, names in COLUMNS.items()}
    address = _find(columns, ADDRESS_COLUMNS) if locate else None
    if address is None and (found["latitude"] is None or found["longitude"] is None):
        raise PlannerError("Kolom latitude dan longitude tidak ditemukan.")
    table = pd.DataFrame(
        {field: raw[name] if name is not None else None for field, name in found.items()},
        index=raw.index,
        dtype=object,
    )
    if address is not None:
        _fill_from_addresses(table, raw[address], locate)
    return table


def _fill_from_addresses(table: pd.DataFrame, addresses: pd.Series, locate: Locate) -> None:
    """Mengisi koordinat yang kosong dari alamatnya."""
    empty = table["latitude"].isna() & table["longitude"].isna()
    wanted = addresses[empty].dropna().astype(str).str.strip()
    wanted = wanted[wanted != ""]
    if len(wanted) > MAX_STOPS:
        raise PlannerError(f"Alamatnya terlalu banyak. Batasnya {MAX_STOPS} titik.")
    results = dict(zip(wanted.index, locate(wanted.tolist()), strict=True))
    missing = [wanted[i] for i, result in results.items() if result is None]
    if missing:
        more = f", dan {len(missing) - 3} lainnya" if len(missing) > 3 else ""
        raise PlannerError(
            f"Alamat tidak ditemukan di New York City: {'; '.join(missing[:3])}{more}. "
            "Tambahkan nama borough, atau isi koordinatnya."
        )
    for i, result in results.items():
        table.loc[i, ["latitude", "longitude"]] = result.latitude, result.longitude


def _number(value) -> float:
    """Angka dari sel, termasuk koma desimal seperti "40,7580"."""
    text = "" if value is None or value is pd.NA else str(value).strip()
    if re.fullmatch(r"[-+]?\d+,\d+", text):
        text = text.replace(",", ".")
    return pd.to_numeric(text or None, errors="coerce")


def minutes_of(value) -> int | None:
    """Jam seperti "13.30", "13:30", atau "13" menjadi menit sejak tengah malam."""
    if value is None or value is pd.NA or value != value or not str(value).strip():
        return None
    match = re.fullmatch(r"(\d{1,2})(?:[.:](\d{1,2}))?(?::\d{2})?", str(value).strip())
    if match:
        # Excel menyimpan 13.30 sebagai angka 13.3, jadi satu angka dibaca sebagai puluhan.
        hour, minute = int(match[1]), int((match[2] or "0").ljust(2, "0"))
        if hour * 60 + minute <= 24 * 60 and minute < 60:
            return hour * 60 + minute
    raise ValueError(value)


def clean_stops(table: pd.DataFrame) -> pd.DataFrame:
    """Merapikan daftar titik dan menolak isi yang tidak bisa dipakai."""
    table = table.reindex(columns=list(COLUMNS)).astype(object)
    for column in ("latitude", "longitude", "load"):
        table[f"{column}_text"] = table[column].notna() & (table[column].astype(str) != "")
        table[column] = pd.to_numeric(table[column].map(_number), errors="coerce")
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

    load = table["load"]
    bad = table.index[(load.isna() & table["load_text"]) | (load % 1 > 0)]
    bad = bad.union(table.index[(load < 0) | (load > MAX_LOAD)])
    if len(bad):
        raise PlannerError(f"Muatan di baris {_rows(bad)} harus bilangan bulat, 0 sampai 1 juta.")
    _clean_windows(table)

    names = table["name"].fillna("").astype(str).map(clean_name)
    fallback = pd.Series([f"Titik {i}" for i in range(1, len(table) + 1)])
    table["name"] = names.where(names != "", fallback)
    return table[list(COLUMNS)]


def _clean_windows(table: pd.DataFrame) -> None:
    """Menyeragamkan jam menjadi "13.30" dan menolak jam yang tidak masuk akal."""
    for column in ("opens", "closes"):
        texts, bad = [], []
        for i, value in table[column].items():
            try:
                minutes = minutes_of(value)
            except ValueError:
                bad.append(i)
                minutes = None
            texts.append(None if minutes is None else f"{minutes // 60:02d}.{minutes % 60:02d}")
        if bad:
            raise PlannerError(f"Jam di baris {_rows(bad)} tidak terbaca. Contoh: 13.30.")
        table[column] = pd.Series(texts, dtype=object)
    wrong = [
        i
        for i, (opens, closes) in enumerate(zip(table["opens"], table["closes"], strict=True))
        if opens is not None and closes is not None and closes <= opens
    ]
    if wrong:
        raise PlannerError(f"Jam tutup di baris {_rows(wrong)} harus setelah jam bukanya.")


def _rows(index) -> str:
    shown = ", ".join(str(i + 1) for i in index[:5])
    return f"{shown}, dan lainnya" if len(index) > 5 else shown
