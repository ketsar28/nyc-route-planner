"""Nginx hanya melayani alamat yang terdaftar, jadi daftarnya harus cocok dengan aplikasinya."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
CONFIG = (ROOT / "infra" / "nginx.contoh.conf").read_text(encoding="utf-8")
PATTERNS = re.findall(r"location ~ (\S+) \{", CONFIG)


def served(path: str) -> bool:
    return any(re.search(pattern, path) for pattern in PATTERNS)


def test_semua_halaman_dilayani():
    pages = re.findall(r'url_path="([^"]+)"', (ROOT / "nyc_app.py").read_text(encoding="utf-8"))
    assert len(pages) == 3
    assert all(served(f"/{page}") for page in ["", *pages])


@pytest.mark.parametrize(
    "path",
    [
        "/.env",
        "/.git/config",
        "/wp-login.php",
        "/_stcore/metrics",
        "/_stcore/agent/openapi.json",
        "/_stcore/upload_file/a/b",
        "/rute/.env",
        "/rute/_stcore/metrics",
        "/@fs/proc/self/environ",
        "/favicon.png.php",
    ],
)
def test_alamat_pancingan_tidak_dilayani(path):
    assert not served(path)


def test_alamat_pengunjung_diteruskan_di_semua_lokasi():
    """Satu proxy_set_header di dalam lokasi membatalkan seluruh baris milik server."""
    for block in re.findall(r"location [^{]+\{(.*?)\n    \}", CONFIG, re.S):
        if "proxy_set_header" in block:
            assert "X-Real-IP $remote_addr" in block
