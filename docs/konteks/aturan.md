# Aturan

## Git

- Satu commit untuk satu hal, dengan pesan singkat berbahasa Indonesia.
- Penulis commit adalah pemilik repo, tanpa baris penulis bersama.
- Perbarui `README.md` bila fitur berubah.
- Push ke `main` langsung merilis aplikasi, jadi jalankan semua tes lebih dulu.

## Tampilan

- Ikon dipakai sesedikit mungkin. Utamakan kata yang jelas.
- Kuning taksi untuk hal utama, warna lain hanya untuk membedakan kendaraan. Warna satu kendaraan sama di peta, linimasa, dan jadwal.
- Rapi pada lebar 320 piksel ke atas, terang maupun gelap.
- Setiap tempat unggah bisa diklik, diseret ke mana saja di halaman, dan ditempel dengan Ctrl+V. Isinya bisa dilihat, diganti, dan dihapus.

## Tulisan

- Bahasa Indonesia yang wajar, singkat, dan mudah dipahami. Hindari istilah teknis di layar.
- Pesan kesalahan menyebut apa yang salah dan di baris mana.
- Setiap angka harus bisa ditelusuri asalnya. Jangan menulis klaim yang belum diukur.

## Kode

- Perhitungan ada di `planner/` dan tidak mengimpor Streamlit atau FastAPI.
- Semua masukan ikut menjadi kunci cache.
- Jangan memakai pickle di aplikasi.
- Isi `riset/` adalah arsip penelitian dan tidak dipakai aplikasi.
