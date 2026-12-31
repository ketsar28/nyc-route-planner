import json
import re
from html.parser import HTMLParser

import pytest

from scripts import buat_situs


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    folder = tmp_path_factory.mktemp("situs")
    original, buat_situs.OUTPUT = buat_situs.OUTPUT, folder
    buat_situs.main()
    buat_situs.OUTPUT = original
    return folder


@pytest.mark.parametrize(("path", "language"), [("index.html", "id"), ("en/index.html", "en")])
def test_halaman_lengkap_untuk_mesin_pencari(site, path, language):
    page = (site / path).read_text(encoding="utf-8")
    assert f'<html lang="{language}">' in page
    assert page.count("<h1>") == 1
    assert "$" not in re.sub(r"<script.*?</script>", "", page, flags=re.S), "ada teks belum terisi"
    title, description = (
        re.search(pattern, page)[1]
        for pattern in (r"<title>(.*?)</title>", r'name="description" content="(.*?)"')
    )
    assert len(title) <= 65
    assert 100 <= len(description) <= 160
    data = json.loads(re.search(r'ld\+json">(.*?)</script>', page, re.S)[1])
    assert {item["@type"] for item in data["@graph"]} == {"WebApplication", "FAQPage"}


def test_semua_berkas_yang_dipakai_ada(site):
    class Links(HTMLParser):
        found: list[str]

        def handle_starttag(self, tag, attrs):
            names = {"img": "src", "link": "href"}
            value = dict(attrs).get(names.get(tag, ""), "")
            if value and not value.startswith("http"):
                self.found.append(value)

    for path in ("index.html", "en/index.html"):
        reader = Links()
        reader.found = []
        reader.feed((site / path).read_text(encoding="utf-8"))
        assert reader.found
        for link in reader.found:
            assert ((site / path).parent / link).resolve().is_file(), link
    for language in ("id", "en"):
        assert (site / f"bagikan-{language}.png").is_file()


def test_kedua_bahasa_punya_isi_yang_sama():
    texts = json.loads((buat_situs.SOURCE / "teks.json").read_text(encoding="utf-8"))
    assert texts["id"].keys() == texts["en"].keys()
