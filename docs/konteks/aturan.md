# Aturan

## Git

- Satu commit untuk satu hal, dengan pesan singkat berbahasa Indonesia.
- Penulis commit adalah pemilik repo, tanpa baris penulis bersama atau tanda "dibuat dengan".
- Jangan menulis nama alat bantu pemrograman atau pembuatnya di kode, komentar, nama berkas, dokumentasi, maupun commit. Jangan membuat berkas aturan khusus satu alat. Aturan proyek cukup di folder ini.
- Dokumentasi diperbarui di setiap perubahan, pada push yang sama: `README.md`, dokumen terkait di `docs/`, dan `status.md`. Paket atau layanan baru ditulis di [08 · Teknologi](../08-teknologi.md).
- Push ke `main` langsung memperbarui cadangan di Streamlit Cloud, jadi jalankan semua tes lebih dulu. Alamat utama baru berubah setelah versinya ditandai dan dipasang di server, lihat [07 · Panduan operasional](../07-panduan-operasional.md#server-sendiri).

## Tampilan

- Ikon dipakai sesedikit mungkin. Utamakan kata yang jelas.
- Kuning taksi untuk hal utama, warna lain hanya untuk membedakan kendaraan. Warna satu kendaraan sama di peta, linimasa, dan jadwal.
- Rapi pada lebar 320 piksel ke atas, termasuk tablet dan HP yang dimiringkan, terang maupun gelap.
- Setiap tempat unggah bisa diklik, diseret ke mana saja di halaman, dan ditempel dengan Ctrl+V. Isinya bisa dilihat, diganti, dan dihapus.
- Animasi dan konsep di laptop harus ada padanannya di HP, dengan sentuhan sebagai pengganti mouse.

## Tulisan

- Bahasa Indonesia yang wajar, singkat, dan mudah dipahami. Hindari istilah teknis di layar.
- Pesan kesalahan menyebut apa yang salah dan di baris mana.
- Setiap angka harus bisa ditelusuri asalnya. Jangan menulis klaim yang belum diukur.

## Kode

- Hal yang berubah menurut waktu, misalnya tahun hak cipta, dihitung sendiri. Jangan ditulis tetap.
- Perhitungan ada di `planner/` dan tidak mengimpor Streamlit atau FastAPI.
- Semua masukan ikut menjadi kunci cache.
- Jangan memakai pickle di aplikasi.
- Teks dari pengguna dan batas ukuran mengikuti [09 · Keamanan](../09-keamanan.md).
- Isi `riset/` adalah arsip penelitian dan tidak dipakai aplikasi.
- Tes tidak memanggil layanan luar.

## Data pengguna

- Daftar titik bisa berisi nama dan alamat pelanggan. Jangan menyimpannya atau mencatatnya di log.
- Mengirim titik milik pengguna ke layanan luar harus dengan pilihan yang jelas, dan mati sejak awal.

## Cara bekerja

- Jalankan tes sebelum menyatakan selesai, dan sebutkan apa yang belum diuji.
- Tes performa menunggu persetujuan pemilik.
- Tanyakan dulu untuk hal yang menghapus data, memakan biaya, atau membutuhkan akun pemilik. Selebihnya pilih yang wajar dan kerjakan.
