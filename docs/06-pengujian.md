# 06 · Pengujian

## Menjalankan

```bash
pip install -r requirements-dev.txt
pytest -n 3               # unit test, API test, dan tes halaman, tiga sekaligus
pytest -m browser -n 2    # tes di Google Chrome, dua sekaligus
ruff check . && ruff format --check .
```

Tes browser membutuhkan Google Chrome, tanpa koneksi internet. Peta dasar diganti latar kosong, jadi peta aslinya diperiksa secara manual. Pencarian alamat memakai jawaban tiruan. Server aplikasinya dinyalakan otomatis oleh tes.

## Yang diuji

| Folder | Jumlah | Yang dipastikan |
|---|---|---|
| `tests/unit/` dan `tests/api/` | 183 | Jarak, prediksi, isi berkas yang memberatkan atau berbahaya, batas pencarian bersamaan, jatah per pengunjung, daftar alamat di Nginx, pembacaan CSV dan Excel, alamat, aturan rute, pencarian, ekspor, halaman pengenalan, serta jawaban dan penolakan API |
| `tests/ui/` | 49 | Setiap halaman terbuka tanpa kesalahan, pengaturannya bekerja, tahun di kaki halaman berganti saat tahun baru, dan kiriman palsu dari browser ditolak |
| `tests/browser/` | 47 | Menu, nama titik berbahaya, tombol tema yang diklik berkali-kali di setiap halaman, Beranda siang dan malam, bagian halaman yang tampil utuh setelah digulir, keterbacaan tabel di kedua tema, cerita dan adu cepat di Beranda, peta, pemutar, mode ikuti, tiga cara unggah, Excel, pencarian alamat, unduhan, tautan pengaturan, gerakan dan sentuhan di HP, serta tampilan di HP, tablet, dan HP miring |

Seluruhnya lolos pada 2 Januari 2027. Tes selain browser dijalankan di Python 3.11 dan 3.13, tes browser di Python 3.13.

GitHub menjalankan semuanya, ditambah pemeriksaan Docker Compose, pada setiap push lewat `.github/workflows/uji.yml`.

## Tes performa

Belum dibuat, sengaja ditunda. Yang perlu diukur nanti: lama membuka halaman pertama kali, waktu `/v1/duration`, dan jumlah pengguna yang bisa menyusun rute bersamaan.

## Menambah tes

- Perhitungan baru di `planner/` perlu unit test.
- Kesalahan yang pernah terjadi perlu tes yang gagal sebelum diperbaiki.
- Tes browser hanya untuk hal yang benar-benar butuh browser, karena paling lambat.
- Pakai waktu pencarian singkat pada tes rute, tetapi jangan di bawah 0,5 detik. Di komputer yang sibuk, 0,2 detik pernah tidak cukup untuk menemukan rute. Uji aturannya, bukan angka persisnya, karena hasil pencarian bisa sedikit berbeda.

## Pemeriksaan manual sebelum rilis

1. Buka keempat halaman pada tampilan terang dan gelap.
2. Di Rute armada, klik nama satu kendaraan. Kamera harus mengikutinya di antara gedung, dan kembali saat diklik lagi.
3. Unggah `contoh-titik.csv`, ubah satu baris, lalu susun rutenya.
4. Unduh lembar sopir, pindai kode QR-nya dengan HP, dan buka jadwal Excel.
5. Cari satu alamat di Durasi perjalanan.
6. Unggah daftar dengan nama seperti `<img src=x onerror=alert(1)>`. Nama itu harus tampil sebagai teks, juga di Excel.
7. Ulangi langkah 1 di HP. Putar kota di Beranda dengan jari, dan pastikan rutenya menggambar dirinya saat petanya terlihat.
