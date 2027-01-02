# Status proyek

Diperbarui 2 Januari 2027.

## Yang sedang jalan

| Bagian | Keadaan |
|---|---|
| Aplikasi | https://rute.ketsarali.my.id, versi 2.7.0 di server sendiri |
| Cadangan | https://nyc-route-planner.streamlit.app |
| REST API | Selesai, belum dibuka untuk umum |
| Docker | Dibangun dan diperiksa GitHub Actions pada setiap push |
| Model | Dilatih ulang 31 Desember 2026, akurasinya diukur pada 216 ribu perjalanan |
| Tes | 232 tes utama dan 47 tes browser lolos |

## Versi 2.7

- **Nginx memakai daftar izin.** Log menunjukkan program pemindai mencari `.env`, `.git`, dan `wp-config.php`. Tidak ada yang bocor, tetapi dulu mereka dijawab halaman Beranda, dan data pemantauan di `/_stcore/metrics` bisa dibuka siapa saja. Kini semuanya 404.
- **Jatah per pengunjung** untuk pencarian rute dan alamat.
- **Kiriman palsu dari browser** diperiksa di server. Kapasitas ribuan angka, tarif raksasa, dan `?seed=1e999` dulu membuat halaman galat bagi pengirimnya.
- **Huruf tak terlihat** di nama titik dibuang. Dulu unduhan Excel gagal karenanya.
- **Unduhan pertama lebih ringan.** Nginx kini memadatkan JavaScript, CSS, dan JSON. Berkas terbesarnya turun dari 2,26 MB ke 0,54 MB.
- **Peta** tidak lagi mencatat galat bila halaman berganti sebelum pustakanya selesai dimuat.

## Versi 2.6

- **Tahun hak cipta** di kaki halaman berganti sendiri setiap tahun (2.6.1). `LICENSE` cukup memuat tahun pertama terbit, jadi tidak perlu diubah.
- **Animasi di HP** setara dengan laptop. Sebelumnya rute, linimasa, dan angka hasil selesai bergerak sebelum pengguna menggulir sampai ke sana.
- **Sentuhan** menggantikan mouse: kota di Beranda dan grafik jam bisa digeser dengan jari.
- **Beranda di layar tegak:** seluruh rute muat di layar, dan adu cepat berdampingan.
- Petunjuk di layar sentuh memakai "ketuk" dan "pilih berkas", bukan "klik" dan "seret".

## Versi 2.5

- **Beranda siang dan malam.** Kota 3D, cerita, dan adu cepat mengikuti tema. Sebelumnya selalu malam, sehingga tombol tema tampak tidak bekerja di sana.
- **Animasi tema** diganti menjadi fajar dan senja. Pemilik tidak menyukai warna yang menyusut ke tombol.

## Versi 2.4

- **Tombol tema** bekerja pada setiap klik. Sebelumnya hanya klik pertama yang berpengaruh.
- **Animasi di setiap bagian** semua halaman, berjalan sekali saat bagiannya terlihat.

## Versi 2.3

- **Keamanan** diperiksa menyeluruh. Batas ukuran kini diperiksa di server, berkas yang memberatkan ditolak, dan pencarian rute bersamaan dibatasi. Lihat [09 · Keamanan](../09-keamanan.md).
- **Rilis ke server sendiri** dengan Docker dan Nginx. Streamlit Cloud tetap menjadi cadangan.
- **Tombol tema** terang dan gelap di menu atas, berlaku di semua halaman.
- **Tabel jadwal** diperbaiki. Judul kolomnya sebelumnya tidak terbaca pada tema gelap.
- **Lisensi MIT**, dan berkas penelitian yang sudah tidak dipakai dihapus.

## Versi 2.2

- **Model baru.** Dilatih dengan 1,14 juta perjalanan, sebelumnya 198 ribu. RMSLE turun dari 0,312 ke 0,299, dan total waktu jadwal tidak lagi 4% terlalu cepat.
- **Rentang perkiraan** mengikuti jarak dan memuat 8 dari 10 perjalanan.
- **Pencarian rute** dilanjutkan dengan tahap merapikan. Armada 100 titik selesai 14 sampai 25% lebih cepat daripada sebelumnya dalam waktu cari yang sama.
- **Lalu lintas per jam** dipakai di sepanjang rute, termasuk yang melewati tengah malam.
- **Jam buka dan tutup, muatan, dan kapasitas** kendaraan, beserta alasan bila ada titik yang dilewati.
- **Cari alamat** di Durasi perjalanan dan Titik saya, termasuk kolom `alamat` di berkas.
- **Excel** untuk masuk dan keluar, dan **lembar sopir** PDF dengan kode QR.
- **Halaman pengenalan** dua bahasa untuk mesin pencari, siap dirilis ke GitHub Pages.
- **Perkiraan biaya** dari upah per jam dan biaya per km.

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
- **GitHub Pages:** nyalakan supaya halaman pengenalan bisa dirilis, lalu daftarkan ke Search Console. Langkahnya di [07 · Panduan operasional](../07-panduan-operasional.md#halaman-pengenalan-dan-mesin-pencari).
- **Tes performa:** ditunda sampai ada persetujuan.

## Berikutnya

Semua rencana dan urutannya ada di [rencana/](rencana/README.md).
