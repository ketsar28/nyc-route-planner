# Status proyek

Diperbarui 31 Desember 2026.

## Yang sedang jalan

| Bagian | Keadaan |
|---|---|
| Aplikasi | https://nyc-route-planner.streamlit.app, versi 2.1 |
| REST API | Selesai, belum dibuka untuk umum |
| Docker | Dibangun dan diperiksa GitHub Actions pada setiap push |
| Tes | 103 tes utama dan 22 tes browser lolos |

## Versi 2.1

- Beranda baru: Manhattan 3D dari titik jemput taksi, cerita yang mengikuti gulir, dan adu cepat dengan cara manual.
- Peta rute: rute menggambar dirinya, linimasa menyatu dengan pemutar, dan kamera bisa mengikuti kendaraan di antara gedung.
- Angka bergulir, grafik yang bergerak halus, dan rekaman pencarian rute di Cara kerja.
- Semua halaman menyesuaikan HP, HP miring, tablet, dan layar lebar.

## Versi 2

- Tampilan baru dengan empat halaman, tema terang dan gelap, dan peta interaktif.
- Titik sendiri lewat klik, seret, atau tempel.
- Rute benar-benar dioptimalkan dan dibandingkan dengan cara manual.
- REST API, Docker Compose, dan tes otomatis.
- Perbaikan: rute lama yang tampil lagi untuk titik berbeda, nomor jalur yang bergeser, dan durasi untuk titik yang sama.

## Menunggu pemilik

- **Hugging Face:** salinan aplikasi di sana tidak berjalan. Perbaiki atau hapus.
- **Tes performa:** ditunda sampai ada persetujuan.
- **Lisensi kode:** belum dipilih.
- **`train.csv` dari Kaggle:** dibutuhkan untuk mengukur akurasi model yang dipakai aplikasi.

## Berikutnya

Semua rencana dan urutannya ada di [rencana/](rencana/README.md). Yang disarankan lebih dulu: cari alamat, berkas Excel, jendela waktu, lalu lembar sopir.
