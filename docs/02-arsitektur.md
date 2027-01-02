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
    R -. alamat .-> G[NYC GeoSearch]
    W -. saran alamat .-> G
```

Garis putus-putus adalah layanan luar. Bila mati, rute dan jadwal tetap dihitung selama titiknya sudah punya koordinat.

## Isi `planner/`

| Berkas | Tugas |
|---|---|
| `geo.py` | Jarak, arah, dan batas wilayah |
| `places.py` | Nama tempat, zona, dan hari |
| `predictor.py` | Prediksi durasi, matriks waktu, dan pengaruh tiap faktor |
| `stops.py` | Membaca dan memeriksa daftar titik |
| `addresses.py` | Mencari koordinat dari alamat |
| `optimizer.py` | Aturan rute, pencarian dengan OR-Tools, dan pembanding cara manual |
| `polish.py` | Merapikan hasil OR-Tools sampai waktu pencarian habis |
| `service.py` | Alur lengkap dari titik menjadi rencana |
| `export.py` | Jadwal, CSV, Excel, biaya, dan tautan Google Maps |
| `driver_sheet.py` | Lembar sopir dalam PDF |
| `limits.py` | Jatah pemakaian per pengunjung |
| `errors.py` | `PlannerError`, kesalahan yang pesannya boleh ditampilkan ke pengguna |

Kode di folder ini tidak boleh mengimpor Streamlit atau FastAPI.

## Isi `ui/`

| Berkas | Tugas |
|---|---|
| `data.py` | Model dan hasil hitung yang disimpan di cache |
| `peta.py`, `komponen/peta.*` | Peta rute, pemutar, linimasa, mode ikuti, dan peta perjalanan |
| `unggah.py`, `komponen/unggah.*` | Kotak unggah: klik, seret, tempel |
| `alamat.py`, `komponen/alamat.*` | Kotak pencarian alamat dengan saran |
| `grafik.py`, `komponen/angka.*`, `komponen/grafik.*` | Angka bergulir dan grafik batang |
| `komponen/beranda.*` | Kota 3D, cerita, dan adu cepat |
| `komponen/pencarian.*` | Rekaman pencarian rute di Cara kerja |
| `komponen/bilah.*` | Tombol tema di menu atas, dan menutup menu di HP setelah halaman dipilih |
| `komponen/gerak.*` | Gerakan masuk setiap bagian halaman saat pertama kali terlihat |
| `komponen/dasar.js` | Fungsi bersama untuk animasi dan pembersihan komponen |
| `komponen/__init__.py` | Mendaftarkan komponen dari berkas HTML, CSS, dan JS senama |
| `penjaga.py` | Memeriksa kiriman browser dan menjatah pemakaian |
| `jadwal.py` | Tabel jadwal yang ringan |
| `tata_letak.py`, `gaya.css` | Judul halaman, kaki halaman dengan tahun hak cipta yang berganti sendiri, dan gaya |

Warna dan huruf dasar diatur di `.streamlit/config.toml`. `gaya.css` hanya untuk hal yang tidak bisa diatur dari sana.

## Alur satu rencana rute

1. Halaman menyusun permintaan dari pengaturan dan daftar titik.
2. `route_plan` di `ui/data.py` memeriksa cache. Semua masukan ikut menjadi kunci.
3. `plan_routes` memeriksa depot lalu menghitung matriks waktu semua pasang titik untuk setiap jam kerja sekaligus.
4. `manual_plan` membuat pembanding, `optimize` mencari rencana terbaik dengan waktu rata-rata selama armada bekerja.
5. `retime` menghitung ulang jadwalnya dengan lalu lintas per jam. Bila ada aturan yang terlewat, rutenya disusun ulang dengan waktu tempuh terlama.
6. Halaman menampilkan peta, linimasa, dan jadwal.

## Keputusan yang perlu diketahui

| Keputusan | Alasan |
|---|---|
| Model disimpan sebagai UBJSON dan JSON, bukan pickle | Pickle terikat pada versi pustaka dan bisa menjalankan kode saat dibuka |
| Seluruh matriks waktu dihitung dalam satu panggilan | Memanggil model per pasang titik membuat 20 titik saja butuh sekitar 6 detik |
| Fitur model dibuat oleh satu fungsi, `trip_features` | Pelatihan dan aplikasi pasti membaca perjalanan dengan cara yang sama |
| OR-Tools dilanjutkan dengan `polish.py` | Dalam dua detik, armada 100 titik selesai 14 sampai 25% lebih cepat daripada dengan OR-Tools saja |
| Berkas unduhan dibuat saat tombolnya ditekan | Halaman tidak menunggu PDF dan Excel yang belum tentu dipakai |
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

## Halaman pengenalan

Streamlit mengirim halaman kosong ke mesin pencari, dan isinya baru muncul setelah JavaScript berjalan. Karena itu ada halaman statis terpisah di `situs/` yang berisi teks biasa dan mengarah ke aplikasi.

| Berkas | Isi |
|---|---|
| `situs/teks.json` | Semua tulisan dalam bahasa Indonesia dan Inggris |
| `situs/templat.html`, `gaya.css`, `gerak.js` | Susunan, gaya, dan animasi rute |
| `situs/publik/` | Gambar untuk dibagikan, dan berkas verifikasi mesin pencari |
| `scripts/buat_situs.py` | Menggabungkan semuanya ke `situs/hasil/`, beserta `sitemap.xml` |

Rute dan angka akurasinya diambil dari `static/beranda.json` dan `artifacts/akurasi_model.json`, jadi ikut berubah saat model diganti. Folder `situs/hasil/` tidak disimpan di repo.

## Data animasi

`scripts/buat_data_beranda.py` membuat `kota.bin`, `beranda.json`, `pencarian.json`, dan `sampul.webp` di `static/`. Jalankan lagi setelah model atau cara penyusunan rute berubah. Bentuk jalannya diambil dari OSRM, jadi skrip ini butuh internet.
