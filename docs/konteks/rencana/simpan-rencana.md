# Simpan rencana

## Tujuan

Rencana dengan titik sendiri bisa dibuka lagi atau dibagikan. Sekarang daftarnya hilang saat halaman ditutup.

## Tahap 1: tanpa database

- Tombol **Simpan ke berkas** mengunduh satu berkas berisi titik, pengaturan, dan urutan rute.
- Kotak unggah menerima berkas itu dan menampilkan rencana yang sama.
- Titik tetap berada di perangkat pengguna.

Tahap ini berukuran M dan sudah memenuhi sebagian besar kebutuhan. Kerjakan ini dulu.

## Tahap 2: tautan bersama

- Rencana disimpan di database dan dibuka lewat tautan acak yang sulit ditebak.
- Ada masa berlaku dan tombol hapus.
- Alamat utama berjalan di server sendiri, jadi datanya bisa disimpan di sana. Cadangan di Streamlit Cloud tidak punya penyimpanan permanen.

## Batasan

Daftar titik bisa berisi nama dan alamat pelanggan. Tahap 2 butuh persetujuan pemilik, penjelasan privasi, dan perubahan bagian privasi di `docs/01-fitur.md`.

## Syarat selesai tahap 1

- [ ] Rencana yang dibuka lagi menampilkan rute yang sama tanpa mencari ulang.
- [ ] Berkas punya nomor versi, dan berkas rusak ditolak dengan pesan yang jelas.
