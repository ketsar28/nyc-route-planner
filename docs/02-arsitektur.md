# 02 · Arsitektur

Perhitungan dipisahkan dari tampilan. Aplikasi web dan REST API memakai fungsi yang sama di `planner/`, jadi hasilnya selalu sejalan.

```mermaid
flowchart LR
    P[Pengguna] --> W[Aplikasi web<br/>nyc_app.py, app_pages, ui]
    S[Sistem lain] --> A[REST API<br/>api]
    W --> R[planner]
    A --> R
    R --> M[(artifacts<br/>model, zona, titik contoh)]
    W -. gambar peta .-> C[CARTO]
    W -. bentuk jalan .-> O[OSRM]
```

Garis putus-putus berjalan di browser. Bila layanan itu mati, rute dan jadwal tetap dihitung.

## Isi `planner/`

| Berkas | Tugas |
|---|---|
| `geo.py` | Jarak, arah, dan batas wilayah |
| `places.py` | Nama tempat, zona, dan hari |
| `predictor.py` | Prediksi durasi, matriks waktu, dan pengaruh tiap faktor |
| `stops.py` | Membaca dan memeriksa daftar titik |
| `optimizer.py` | Penyusunan rute dan pembanding cara manual |
| `service.py` | Alur lengkap dari titik menjadi rencana |
| `export.py` | Jadwal, CSV, dan tautan Google Maps |
| `errors.py` | `PlannerError`, kesalahan yang pesannya boleh ditampilkan ke pengguna |

Kode di folder ini tidak boleh mengimpor Streamlit atau FastAPI.

## Isi `ui/`

| Berkas | Tugas |
|---|---|
| `data.py` | Model dan hasil hitung yang disimpan di cache |
| `peta.py`, `komponen/peta.*` | Peta rute, pemutar, linimasa, mode ikuti, dan peta perjalanan |
| `unggah.py`, `komponen/unggah.*` | Kotak unggah: klik, seret, tempel |
| `grafik.py`, `komponen/angka.*`, `komponen/grafik.*` | Angka bergulir dan grafik batang |
| `komponen/beranda.*` | Kota 3D, cerita, dan adu cepat |
| `komponen/pencarian.*` | Rekaman pencarian rute di Cara kerja |
| `komponen/menu.*` | Menutup menu di HP setelah halaman dipilih |
| `komponen/dasar.js` | Fungsi bersama untuk animasi |
| `komponen/__init__.py` | Mendaftarkan komponen dari berkas HTML, CSS, dan JS senama |
| `jadwal.py` | Tabel jadwal yang ringan |
| `tata_letak.py`, `gaya.css` | Judul halaman, kaki halaman, dan gaya |

Warna dan huruf dasar diatur di `.streamlit/config.toml`. `gaya.css` hanya untuk hal yang tidak bisa diatur dari sana.

## Alur satu rencana rute

1. Halaman menyusun permintaan dari pengaturan dan daftar titik.
2. `route_plan` di `ui/data.py` memeriksa cache. Semua masukan ikut menjadi kunci.
3. `plan_routes` memeriksa depot lalu menghitung matriks waktu semua pasang titik sekaligus.
4. `manual_plan` membuat pembanding, `optimize` mencari rencana terbaik.
5. Halaman menampilkan peta, linimasa, dan jadwal.

## Keputusan yang perlu diketahui

| Keputusan | Alasan |
|---|---|
| Model disimpan sebagai UBJSON dan JSON, bukan pickle | Pickle terikat pada versi pustaka dan bisa menjalankan kode saat dibuka |
| Seluruh matriks waktu dihitung dalam satu panggilan | Memanggil model per pasang titik membuat 20 titik saja butuh sekitar 6 detik |
| Kode jalur dihitung ulang, bukan dibaca dari encoder lama | Encoder lama hanya berisi 224 dari 225 jalur, sehingga sebagian kode bergeser |
| Pustaka peta disimpan di `static/` | Tidak bergantung pada CDN, versinya tidak berubah sendiri |
| `xgboost-cpu`, bukan `xgboost` | Jauh lebih kecil karena tanpa pustaka GPU |
| Bentuk jalan diambil dari browser | Server tidak menunggu layanan luar |
| Kota 3D ditulis dengan WebGL langsung, tanpa pustaka | Hanya menggambar titik dan garis, jadi tidak perlu menambah ratusan kilobyte |
| Rute di Beranda dan rekaman pencarian dihitung lebih dulu | Halaman pertama terbuka cepat dan hasilnya selalu sama |
| Animasi berhenti saat tidak terlihat | Menghemat baterai. Ketajaman kota 3D juga turun sendiri di perangkat yang lambat |

## Menjaga aplikasi tetap ringan

- Mesin Streamlit sendiri sekitar 2,2 MB dan hanya diunduh sekali. Yang bisa dijaga adalah tambahan di atasnya.
- Hindari `st.dataframe`, `st.code`, dan grafik bawaan. Masing-masing mengunduh pustaka besar. Tabel yang bisa diubah hanya muncul setelah pengguna memasukkan titiknya sendiri.
- Saat mengikuti kendaraan, nama jalan dan penanda kendaraan lain disembunyikan. Ketajaman peta turun sendiri di perangkat yang lambat.
- Prediksi dan rute disimpan di cache, jadi permintaan yang sama tidak dihitung ulang.

## Data animasi

`scripts/buat_data_beranda.py` membuat `kota.bin`, `beranda.json`, `pencarian.json`, dan `sampul.webp` di `static/`. Jalankan lagi setelah model atau cara penyusunan rute berubah. Bentuk jalannya diambil dari OSRM, jadi skrip ini butuh internet.
