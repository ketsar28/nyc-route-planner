# Resep pekerjaan

Langkah untuk pekerjaan yang berulang. Semua resep berakhir dengan daftar **Selesai** di bagian bawah.

## Menyiapkan komputer

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements-dev.txt
streamlit run nyc_app.py          # http://localhost:8501
```

## Menambah halaman

1. Buat `app_pages/nama.py`. Mulai dengan `page_header(judul, penjelasan)` dari `ui/tata_letak.py`.
2. Daftarkan di `nyc_app.py` dengan `st.Page` dan `url_path`.
3. Tambahkan alamatnya ke daftar di `infra/nginx.contoh.conf`, dan ke pengaturan Nginx di server saat merilis. Tanpa itu halamannya dijawab 404.
4. Tambahkan tes di `tests/ui/test_halaman.py`, dan alamatnya di `test_tidak_melebar_di_hp`.
5. Tambahkan ke [01 · Fitur](../01-fitur.md).

## Menambah komponen beranimasi

1. Buat `nama.html`, `nama.css`, dan `nama.js` di `ui/komponen/`, lalu daftarkan dengan `component("nama")`.
2. Pakai `animateWhileVisible` dari `dasar.js`, supaya animasinya berhenti saat tidak terlihat.
3. Sediakan tampilan diam yang lengkap untuk pengguna yang mematikan animasi, dan uji dengan `emulate_media(reduced_motion="reduce")`.
4. Bersihkan semua pendengar kejadian saat komponen dilepas, dan akhiri fungsinya dengan `return renew(parentElement, pembersih)`. Contohnya `unggah.js`.

## Menambah aturan rute

1. Tambahkan kolom di `Settings` pada `planner/optimizer.py`, dengan nilai awal yang tidak mengubah hasil lama.
2. Periksa nilainya di `_check`, lalu terapkan di `optimize`, `polish`, dan `follows_rules`.
3. Bila memengaruhi jam tiba, ubah juga `build_route`. Jadwal yang tampil dihitung di sana.
4. Putuskan apakah `manual_plan` ikut aturan ini. Bila tidak, sembunyikan perbandingannya.
5. Tambahkan pengaturannya di `app_pages/rute.py` dalam **Aturan lain**, dan di `RouteRequest` pada `api/schemas.py`.
6. Tulis tes dengan matriks kecil yang jawabannya bisa dihitung sendiri. Contohnya `MATRIX` di `tests/unit/test_optimizer.py`.
7. Perbarui [04 · Penyusunan rute](../04-penyusunan-rute.md) dan [05 · REST API](../05-api.md).

## Menambah kolom pada daftar titik

1. Tambahkan pilihan judul kolom dan pemeriksaannya di `planner/stops.py`. Kolom lama harus tetap diterima tanpa kolom baru.
2. Tambahkan ke tabel di `own_stops_editor` dan ke `TEMPLATE` pada `app_pages/rute.py`.
3. Teruskan nilainya lewat `planner/service.py`.
4. Tambahkan ke `Stop` di `api/schemas.py`.
5. Uji kolom kosong, isi yang salah, dan berkas lama.

## Menambah endpoint API

1. Tulis bentuk masukan dan jawabannya di `api/schemas.py`. Masukan mewarisi `Strict`.
2. Tulis endpoint di `api/main.py` dan panggil fungsi dari `planner/`.
3. Uji jawaban benar, masukan salah, dan kolom tak dikenal di `tests/api/test_api.py`.
4. Tambahkan contoh ke [05 · REST API](../05-api.md) dari jawaban asli, bukan karangan.

## Menambah tempat terkenal

1. Tambahkan nama dan koordinatnya di `PLACES` pada `planner/places.py`.
2. Jalankan `pytest`. Tempat di luar wilayah akan ketahuan.

## Mengganti model

Langkah pelatihannya ada di [03 · Model durasi](../03-model-durasi.md#melatih-ulang). Setelah itu perbarui:

1. `artifacts/duration_model.ubj`.
2. `artifacts/zone_centers.json` dan `ZONE_NAMES` di `planner/places.py`, hanya bila letak zonanya diubah.
3. `artifacts/akurasi_model.json`, ditulis otomatis oleh `scripts/latih_model.py`.
4. `tests/unit/acuan_prediksi.json`, dan durasi contoh di `tests/ui` dan `tests/browser`.
5. Data animasi dan angka Beranda: `python scripts/buat_data_beranda.py`.
6. Angka di [03 · Model durasi](../03-model-durasi.md), README, dan [pengetahuan.md](pengetahuan.md).

## Memperbaiki bug

1. Ulangi masalahnya dan catat langkahnya.
2. Tulis tes yang gagal karena bug itu.
3. Perbaiki sebabnya, bukan gejalanya, lalu pastikan tesnya lolos.
4. Bila sebabnya tidak terduga, catat di tabel jebakan pada [kode.md](kode.md).

## Selesai

- [ ] `pytest`, `pytest -m browser -n 2`, dan `ruff check . && ruff format --check .` lolos.
- [ ] Sudah dilihat di lebar 320 dan 1440 piksel, terang dan gelap.
- [ ] README, dokumen terkait, dan [status.md](status.md) sudah sesuai.
- [ ] Tidak ada kata sandi, token, atau data pribadi.
- [ ] Di-commit per pekerjaan lalu di-push ke `main`.
- [ ] Hasil GitHub Actions hijau.
- [ ] Versi baru ditandai dan dipasang di server bila aplikasinya berubah, lihat [07 · Panduan operasional](../07-panduan-operasional.md#server-sendiri).
- [ ] Alamat https://rute.ketsarali.my.id dan https://nyc-route-planner.streamlit.app terbuka dengan benar.
