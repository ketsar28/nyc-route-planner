# 08 · Teknologi

Semua yang dipakai proyek ini, untuk apa, dan di mana letaknya. Versi di tabel adalah yang terpasang saat diuji pada 1 Januari 2027. Batas versi yang diizinkan ada di berkas `requirements`.

## Ringkasan

| Lapisan | Teknologi |
|---|---|
| Bahasa | Python 3.11 ke atas, JavaScript, CSS, HTML |
| Aplikasi web | Streamlit |
| REST API | FastAPI dan Uvicorn |
| Prediksi durasi | XGBoost |
| Penyusunan rute | Google OR-Tools |
| Peta dan alamat | MapLibre GL, OpenStreetMap, CARTO, OSRM, NYC GeoSearch |
| Berkas unduhan | openpyxl, fpdf2, segno |
| Animasi | WebGL, Canvas 2D, SVG, dan CSS |
| Pengujian | pytest dan Playwright |
| Rilis | Docker dan Nginx di server sendiri, Streamlit Community Cloud sebagai cadangan, GitHub Actions |

Proyek ini tidak memakai database, login, maupun kunci rahasia.

## Python di aplikasi

| Paket | Versi | Dipakai untuk | Letak |
|---|---|---|---|
| Streamlit | 1.69 | Halaman, menu, formulir, tabel, dan cache | `nyc_app.py`, `app_pages/`, `ui/` |
| XGBoost (`xgboost-cpu`) | 3.5 | Memperkirakan lama perjalanan | `planner/predictor.py` |
| OR-Tools | 9.15 | Membagi dan mengurutkan titik sesuai aturan | `planner/optimizer.py` |
| NumPy | 2.5 | Hitungan jarak, matriks waktu, dan pencarian lanjutan (*ruin and recreate*) | `planner/`, terutama `planner/polish.py` |
| pandas | 3.1 | Membaca CSV dan menyusun jadwal | `planner/stops.py`, `planner/export.py` |
| PyArrow | 26.0 | Membaca data titik contoh berformat Parquet | `artifacts/customer_pool.parquet` |
| openpyxl | 3.1 | Membaca dan membuat berkas Excel | `planner/stops.py`, `planner/export.py` |
| fpdf2 | 2.9 | Lembar sopir dalam PDF | `planner/driver_sheet.py` |
| segno | 1.6 | Kode QR ke Google Maps | `planner/driver_sheet.py` |
| FastAPI | 0.169 | Alamat API, pemeriksaan masukan, dan dokumentasi otomatis | `api/main.py` |
| Pydantic | 2.14 | Bentuk data masuk dan keluar API, terpasang bersama FastAPI | `api/schemas.py` |
| Uvicorn | 0.58 | Server untuk API | `compose.yaml` |

## Di browser

Komponen beranimasi ditulis langsung dengan JavaScript, tanpa React, tanpa npm, dan tanpa tahap build. Semuanya didaftarkan lewat Streamlit Custom Components v2.

| Teknologi | Dipakai untuk | Letak |
|---|---|---|
| MapLibre GL 5.24.2 | Peta interaktif dan gedung 3D | `static/maplibre-gl.js`, `ui/komponen/peta.js` |
| WebGL | Kota 3D di Beranda, ditulis tanpa pustaka tambahan | `ui/komponen/beranda.js` |
| Canvas 2D | Adu cepat dan rekaman pencarian rute | `ui/komponen/beranda.js`, `ui/komponen/pencarian.js` |
| SVG | Logo dan garis jalur kereta di kepala halaman | `static/*.svg` |
| Shadow DOM | Gaya komponen tidak bercampur dengan gaya halaman | `ui/komponen/` |
| CSS Grid dan container query | Susunan yang menyesuaikan lebar layar | `ui/gaya.css`, `ui/komponen/*.css` |
| IntersectionObserver dan ResizeObserver | Animasi berhenti saat tidak terlihat, dan ukuran mengikuti layar | `ui/komponen/dasar.js`, `ui/komponen/beranda.js` |
| Pointer Events dan DeviceOrientation | Memutar kota dan menggeser grafik dengan jari, dan menggerakkan kota saat HP Android dimiringkan | `ui/komponen/beranda.js`, `ui/komponen/grafik.js` |
| Huruf Archivo | Seluruh tulisan dan PDF, disimpan sendiri supaya tidak memanggil server lain | `static/archivo.woff2`, `artifacts/huruf/` |

## Layanan luar

| Layanan | Dipakai untuk | Kunci akses |
|---|---|---|
| OpenStreetMap dan CARTO | Gambar peta terang dan gelap | Tidak perlu |
| OSRM, server publik | Bentuk jalan pada garis rute | Tidak perlu |
| NYC GeoSearch | Mengubah alamat menjadi koordinat dan memberi saran alamat | Tidak perlu |
| Google Maps | Tautan navigasi, hanya saat diklik | Tidak perlu |

Yang terjadi bila layanannya mati dijelaskan di [pengetahuan dasar](konteks/pengetahuan.md#layanan-luar).

## Data dan model

| Berkas | Format | Isi |
|---|---|---|
| `artifacts/duration_model.ubj` | UBJSON | Model XGBoost |
| `artifacts/akurasi_model.json` | JSON | Akurasi, koreksi rata-rata, dan rentang perkiraan |
| `artifacts/zone_centers.json` | JSON | Pusat 15 zona untuk pilihan depot |
| `artifacts/customer_pool.parquet` | Parquet | Kumpulan titik untuk contoh |
| `static/kota.bin` | Bilangan biner 16 bit | Titik kota 3D |
| `static/beranda.json`, `static/pencarian.json` | JSON | Rute untuk Beranda dan rekaman pencarian |

Model disimpan sebagai UBJSON, bukan pickle, karena pickle bisa menjalankan kode saat dibuka dan mudah rusak saat versi paket berubah.

## Pengujian dan kualitas kode

| Alat | Versi | Dipakai untuk |
|---|---|---|
| pytest | 9.2 | Menjalankan semua tes |
| pytest-xdist | 3.9 | Menjalankan tes secara bersamaan |
| Streamlit AppTest | bersama Streamlit | Tes halaman tanpa browser |
| HTTPX | 0.29 | Tes API |
| Playwright | 1.66 | Tes di Google Chrome |
| Ruff | 0.17 | Memeriksa dan merapikan kode Python |

## Rilis dan server

| Alat | Dipakai untuk | Letak |
|---|---|---|
| Streamlit Community Cloud | Menjalankan aplikasi web, terbarui setiap push ke `main` | `requirements.txt` |
| defusedxml | Menolak berkas Excel dengan isi XML berbahaya | `requirements.txt`, dipakai openpyxl |
| pip-audit | Memeriksa celah keamanan pada paket Python | `.github/workflows/uji.yml` |
| Nginx dan certbot | HTTPS, header keamanan, daftar alamat yang dilayani, pemadatan gzip, serta batas permintaan dan sambungan di server sendiri | `infra/nginx.contoh.conf` |
| GitHub Container Registry | Tempat image rilis | `.github/workflows/rilis.yml` |
| Docker dan Docker Compose | Menjalankan aplikasi web dan API di komputer atau server sendiri | `Dockerfile`, `compose.yaml` |
| GitHub Actions | Tes otomatis dan rilis halaman pengenalan pada setiap push | `.github/workflows/` |
| GitHub Pages | Halaman pengenalan untuk mesin pencari | `situs/`, `scripts/buat_situs.py` |
| schema.org, Open Graph, sitemap | Keterangan untuk mesin pencari dan kartu saat tautannya dibagikan | `situs/templat.html`, `scripts/buat_situs.py` |

## Tahap penelitian

Hanya dipakai di notebook dalam folder `riset/`, tidak dipasang bersama aplikasi: scikit-learn (K-Means dan pembagian data), LightGBM sebagai pembanding, SHAP untuk membaca pengaruh faktor, Matplotlib dan Seaborn untuk grafik, serta Jupyter Notebook.

## Memperbarui dokumen ini

Setiap paket, pustaka, atau layanan yang ditambah atau dihapus ditulis di sini pada perubahan yang sama. Lihat versi yang terpasang dengan `pip list`.
