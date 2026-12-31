from ui.teks import plain


def test_tautan_dan_gambar_menjadi_teks_biasa():
    text = plain("![x](https://situs.test/a.png) [klik](https://situs.test) :red[a] $b$")
    assert "](" not in text
    assert text.startswith("\\!\\[x\\]\\(https")
    assert "https://" not in text.replace("\\", "")


def test_tulisan_biasa_tidak_berubah():
    assert plain("Toko Baru 12 Jakarta") == "Toko Baru 12 Jakarta"
