# Pedoman tampilan dan bahasa

Kesan yang dicari: papan petunjuk transportasi New York. Tegas, bersih, dan langsung terbaca. Peta dan angka menjadi pusat perhatian, bukan hiasan.

## Warna

| Peran | Terang | Gelap |
|---|---|---|
| Latar | `#ffffff` | `#101216` |
| Permukaan kedua | `#f3f4f6` | `#1b1e24` |
| Teks | `#14161a` | `#eceef2` |
| Garis | `#dcdfe4` | `#31353d` |
| Tautan | `#1757ac` | `#84b9f3` |

- Kuning taksi `#f7c325` hanya untuk tombol utama, logo, dan titik di sampul. Tulisan di atasnya selalu gelap.
- Delapan warna kendaraan sudah diperiksa supaya bisa dibedakan, termasuk oleh orang dengan buta warna. Urutannya tetap. Kendaraan 1 selalu biru.
- Warna tidak pernah menjadi satu-satunya pembeda. Selalu ada nomor kendaraan atau tulisan.

Ubah warna dasar di `.streamlit/config.toml`, bukan di CSS.

## Huruf dan bentuk

- Huruf: Archivo, disimpan di `static/`. Judul tebal dan rapat.
- Sudut tombol dan kartu 10 piksel, sampul 20 piksel.
- Tanpa bayangan tebal, gradien, maupun emoji.
- Ikon hampir tidak dipakai. Bila sebuah kata cukup jelas, pakai kata.

## Susunan

- Lebar isi maksimal 1280 piksel.
- Halaman kerja: pengaturan di kiri, hasil di kanan. Di HP pengaturan tampil lebih dulu.
- Pengaturan yang jarang dipakai masuk ke **Aturan lain**.
- Halaman tidak boleh kosong saat pertama dibuka. Tampilkan contoh atau penjelasan langkah berikutnya.

## Gerakan

- Hanya untuk membantu memahami, seperti kendaraan yang bergerak di peta.
- Berhenti bila pengguna mematikan animasi di perangkatnya.

## Bahasa

- Bahasa Indonesia yang wajar, pendek, dan sopan. Sapa pengguna dengan "Anda" bila perlu.
- Hindari istilah teknis di layar. Tulis "waktu bongkar", bukan "service time".
- Tombol memakai kata kerja: Susun rute, Hapus daftar, Unduh jadwal.
- Jam ditulis `09.00`, angka desimal memakai koma.
- Pesan kesalahan menyebut apa yang salah, di mana, dan cara memperbaikinya.
- Sebut "perkiraan" untuk hasil model.
