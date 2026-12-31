# Pedoman tampilan dan bahasa

Kesan yang dicari: New York pada malam hari dan peta jalur keretanya. Modern, hidup, dan langsung terbaca. Pemilik menganggap halaman yang hanya berisi kotak dan teks terlalu statis, jadi setiap halaman punya satu bagian yang bergerak dan bisa dimainkan.

| Halaman | Bagian yang hidup |
|---|---|
| Beranda | Kota 3D yang mengikuti gulir, dan adu cepat |
| Rute armada | Rute yang menggambar dirinya, linimasa, dan kamera yang mengikuti kendaraan |
| Durasi perjalanan | Taksi di peta, angka bergulir, dan batang jam yang bisa diklik |
| Cara kerja | Rekaman pencarian rute |

## Warna

| Peran | Terang | Gelap |
|---|---|---|
| Latar | `#ffffff` | `#101216` |
| Permukaan kedua | `#f3f4f6` | `#1b1e24` |
| Teks | `#14161a` | `#eceef2` |
| Garis | `#dcdfe4` | `#31353d` |
| Tautan | `#1757ac` | `#84b9f3` |

- Pengguna bisa mengganti tema dari tombol di kanan atas. Setiap perubahan tampilan diperiksa di kedua tema.
- Menu dan kepala halaman selalu gelap `#0b0d11`, juga pada tema terang.
- Beranda berganti siang `#eef2f7` dan malam `#0b0d11`. Warnanya ada di `--langit` pada `beranda.css` dan `SKY` pada `beranda.js`, keduanya harus sama.
- Kuning taksi `#f7c325` untuk tombol utama, logo, angka terpenting, dan cahaya kota. Tulisan di atasnya selalu gelap.
- Delapan warna kendaraan sudah diperiksa supaya bisa dibedakan, termasuk oleh orang dengan buta warna. Urutannya tetap. Kendaraan 1 selalu biru. Di Beranda dan Cara kerja, kuning diganti merah muda supaya tidak menyatu dengan cahaya kota.
- Warna tidak pernah menjadi satu-satunya pembeda. Selalu ada nomor kendaraan atau tulisan.

Ubah warna dasar di `.streamlit/config.toml`. Bila **Permukaan kedua** berubah, ubah juga `--permukaan` di `ui/gaya.css`, yang dipakai kepala tabel.

## Huruf dan bentuk

- Huruf: Archivo, disimpan di `static/`. Judul tebal dan rapat.
- Sudut tombol 10 piksel, kartu 14 sampai 18 piksel.
- Tanpa bayangan tebal, gradien, maupun emoji.
- Ikon hampir tidak dipakai. Bila sebuah kata cukup jelas, pakai kata.

## Susunan

- Lebar isi maksimal 1280 piksel.
- Halaman kerja: pengaturan di kiri, hasil di kanan. Di tablet dan HP pengaturan tampil lebih dulu dalam dua kolom, lalu layar dibawa ke hasil setelah tombolnya ditekan.
- Titik ubah susunan ada di `ui/gaya.css`: 1000 piksel untuk halaman rute, 900 untuk grafik, 640 untuk HP, dan tinggi 500 untuk HP miring.
- Ukuran huruf angka mengikuti lebar kartunya, jadi angka tidak boleh terpotong.
- Periksa perubahan pada 320, 390, 768, 844 x 390, 1024, dan 1280 piksel.
- Pengaturan yang jarang dipakai masuk ke **Aturan lain**.
- Halaman tidak boleh kosong saat pertama dibuka. Tampilkan contoh atau penjelasan langkah berikutnya.

## Gerakan

- Gerakan berasal dari datanya: rute, waktu, dan titik yang sebenarnya. Jangan menambah hiasan yang tidak ada artinya.
- Setiap bagian baru ikut bergerak saat pertama kali terlihat lewat `ui/komponen/gerak.js`. Isinya tidak boleh disembunyikan lebih dulu.
- Gerakan pembuka baru dimulai saat bagiannya terlihat, bukan saat halaman dimuat. Di HP hampir semua hasil berada di bawah layar pertama. Pakai `onFirstView` dari `dasar.js`.
- Semua yang memakai mouse atau hover harus punya padanan sentuh, tanpa mengganggu gulir: beri `touch-action: pan-y pinch-zoom`. Petunjuknya dibedakan dengan kelas `mouse` dan `sentuh`.
- Halaman harus tetap cepat. Animasi hanya berjalan saat terlihat.
- Berhenti bila pengguna mematikan animasi di perangkatnya, dan isinya tetap lengkap.
- Kepala setiap halaman gelap dengan garis jalur kereta yang menggambar dirinya.

## Bahasa

- Bahasa Indonesia yang wajar, pendek, dan sopan. Sapa pengguna dengan "Anda" bila perlu.
- Hindari istilah teknis di layar. Tulis "waktu bongkar", bukan "service time".
- Tombol memakai kata kerja: Susun rute, Hapus daftar, Unduh jadwal.
- Jam ditulis `09.00`, angka desimal memakai koma.
- Pesan kesalahan menyebut apa yang salah, di mana, dan cara memperbaikinya.
- Sebut "perkiraan" untuk hasil model.
