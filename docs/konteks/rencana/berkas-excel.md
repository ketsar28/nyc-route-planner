# Berkas Excel

## Tujuan

Berkas `.xlsx` bisa langsung diunggah. Sekarang pengguna diminta menyimpannya sebagai CSV atau menyalin tabelnya.

## Cara mengerjakan

1. `ui/komponen/unggah.js`: terima `.xlsx`, kirim isinya sebagai base64. Klik, seret, dan Ctrl+V harus tetap bekerja.
2. `planner/stops.py`: fungsi baru yang membaca lembar pertama dengan `pandas.read_excel`, lalu memakai `clean_stops` yang sudah ada.
3. Tambahkan `openpyxl` di `requirements.txt`.
4. Hasil jadwal juga bisa diunduh sebagai `.xlsx`, satu lembar per kendaraan.

## Batasan

- Naikkan batas ukuran seperlunya. Berkas Excel adalah arsip terkompresi, jadi batasi juga jumlah baris yang dibaca.
- Excel berbahasa Indonesia bisa menyimpan koordinat dengan koma, misalnya `40,7580`. Tangani dan uji.
- Nama titik yang diawali `=` tidak boleh menjadi rumus di berkas hasil.

## Syarat selesai

- [ ] Ketiga cara memasukkan berkas diuji dengan `.xlsx`.
- [ ] Berkas rusak dan berkas berkata sandi diberi pesan yang jelas.
