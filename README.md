# NYC Route Planner

Menyusun rute pengantaran untuk armada di New York City dan memperkirakan lama perjalanan antara dua tempat, berdasarkan catatan perjalanan taksi kota.

**Coba langsung:** https://rute.ketsarali.my.id

![Beranda: Manhattan malam hari yang tersusun dari titik jemput taksi](docs/gambar/beranda.webp)

## Yang bisa dilakukan

- **Menyusun rute armada.** Masukkan sampai 100 titik dan 8 kendaraan. Aplikasi membagi titik, mengurutkan kunjungan, lalu menampilkan jam tiba di setiap titik.
- **Memakai titik sendiri.** Pilih berkas Excel atau CSV, seret ke mana saja di halaman, atau tempel dengan Ctrl+V. Isinya boleh alamat atau koordinat, dan bisa diperiksa, diubah, diganti, serta dihapus.
- **Menepati jam dan muatan.** Setiap titik bisa punya jam buka, jam tutup, dan muatan. Setiap kendaraan bisa punya kapasitas sendiri.
- **Memutar perjalanan di peta.** Setiap kendaraan bergerak sesuai jadwalnya. Klik nama kendaraan untuk mengikutinya di antara gedung 3D.
- **Membawa hasilnya.** Unduh lembar sopir berupa PDF dengan kode QR, jadwal Excel atau CSV, atau buka rutenya di Google Maps.
- **Menghitung biaya.** Isi upah per jam dan biaya per km untuk melihat perkiraan biaya dan penghematannya.
- **Memperkirakan durasi.** Pilih dua tempat, lihat durasi pada tiap jam dan faktor yang memengaruhinya.
- **Dijaga di server.** Isi berkas dan kiriman browser diperiksa ulang, pemakaian dijatah per pengunjung, dan hanya alamat yang dikenal yang dilayani.
- **Nyaman di HP.** Kota 3D dan grafik jam digerakkan dengan jari, dan tampilannya bisa terang atau gelap.
- **Memakai lewat API.** Perhitungan yang sama tersedia sebagai REST API.

![Kamera mengikuti kendaraan di antara gedung Manhattan](docs/gambar/ikuti.webp)

## Menjalankan di komputer sendiri

Butuh Python 3.11 atau lebih baru.

```bash
git clone https://github.com/ketsar28/nyc-route-planner.git
cd nyc-route-planner
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS dan Linux
pip install -r requirements.txt
streamlit run nyc_app.py
```

Aplikasi terbuka di http://localhost:8501. Tidak perlu akun, kunci API, atau database.

Lebih suka Docker? Perintah ini menjalankan aplikasi web dan REST API sekaligus:

```bash
docker compose up --build
```

## Cara kerja singkat

1. Model XGBoost memperkirakan waktu tempuh antara semua pasang titik untuk setiap jam kerja.
2. Google OR-Tools membagi titik ke kendaraan sesuai aturan, lalu susunannya terus dirapikan sampai waktu pencarian habis.
3. Hasilnya dibandingkan dengan cara manual, supaya terlihat berapa waktu yang dihemat.

Pada contoh di Beranda, armada selesai dalam 2 jam 54 menit, sedangkan cara manual butuh 3 jam 56 menit. Hasil untuk titik lain bisa berbeda.

## Teknologi

| Bagian | Dibuat dengan |
|---|---|
| Aplikasi web | Python, Streamlit, JavaScript, CSS |
| Prediksi durasi | XGBoost |
| Penyusunan rute | Google OR-Tools |
| Peta dan animasi | MapLibre GL, WebGL, Canvas, OpenStreetMap, CARTO, OSRM |
| Pencarian alamat | NYC GeoSearch |
| Excel dan PDF | openpyxl, fpdf2, segno |
| REST API | FastAPI |
| Pengujian dan rilis | pytest, Playwright, Ruff, pip-audit, GitHub Actions, Docker, dan Nginx di server sendiri, dengan cadangan di Streamlit Community Cloud |

Daftar lengkap beserta versi dan letaknya ada di [08 · Teknologi](docs/08-teknologi.md).

## Batasannya

Pola lalu lintas berasal dari paruh pertama 2016. Macet mendadak, cuaca, dan penutupan jalan belum diperhitungkan. Pada 216 ribu perjalanan uji, perkiraannya meleset rata-rata 2,8 menit. Penjelasan lengkapnya ada di [Model durasi](docs/03-model-durasi.md).

## Susunan folder

| Folder | Isi |
|---|---|
| `nyc_app.py` | Pintu masuk aplikasi web |
| `app_pages/` | Empat halaman aplikasi |
| `ui/` | Peta, animasi, grafik, unggah berkas, dan gaya tampilan |
| `planner/` | Prediksi durasi dan penyusunan rute, tanpa ketergantungan pada tampilan |
| `api/` | REST API |
| `artifacts/` | Model beserta akurasinya, zona, titik contoh, dan huruf untuk PDF |
| `static/` | Huruf, logo, data animasi, dan pustaka peta |
| `situs/` | Halaman pengenalan untuk mesin pencari, dalam bahasa Indonesia dan Inggris |
| `tests/` | Unit test, API test, tes halaman, dan tes browser |
| `riset/` | Notebook dan laporan dari tahap penelitian |
| `infra/` | Pengaturan Docker dan Nginx untuk server sendiri |
| `scripts/` | Pelatihan model, pembuatan data animasi, dan pembuatan halaman pengenalan |

## Dokumentasi

| Dokumen | Dibaca saat |
|---|---|
| [01 · Fitur](docs/01-fitur.md) | Ingin tahu cara memakai setiap halaman |
| [02 · Arsitektur](docs/02-arsitektur.md) | Akan mengubah kode |
| [03 · Model durasi](docs/03-model-durasi.md) | Ingin tahu asal angka dan akurasinya |
| [04 · Penyusunan rute](docs/04-penyusunan-rute.md) | Ingin tahu cara titik dibagi dan diurutkan |
| [05 · REST API](docs/05-api.md) | Akan menghubungkan sistem lain |
| [06 · Pengujian](docs/06-pengujian.md) | Akan menjalankan atau menambah tes |
| [07 · Panduan operasional](docs/07-panduan-operasional.md) | Akan merilis atau mengatasi gangguan |
| [08 · Teknologi](docs/08-teknologi.md) | Ingin tahu semua teknologi yang dipakai dan fungsinya |
| [09 · Keamanan](docs/09-keamanan.md) | Ingin tahu perlindungan yang ada, atau akan mengubah masukan pengguna |
| [Konteks proyek](docs/konteks/README.md) | Baru membuka proyek ini, atau akan melanjutkan pengembangannya |
| [Rencana fitur](docs/konteks/rencana/README.md) | Ingin tahu yang masih kurang dan apa berikutnya |

## Sumber dan lisensi

Kode ini boleh dipakai, diubah, dan dibagikan dengan [lisensi MIT](LICENSE), selama nama pembuatnya tetap dicantumkan.

Data perjalanan: catatan taksi kuning New York City, paruh pertama 2016. Alamat: NYC GeoSearch. Peta: OpenStreetMap dan CARTO. Bentuk jalan: OSRM. Pustaka peta: MapLibre GL ([lisensi](static/maplibre-gl.LICENSE.txt)).
