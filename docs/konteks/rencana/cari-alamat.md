# Cari alamat

## Tujuan

Pengguna mengetik "350 5th Ave", bukan mencari koordinatnya.

## Yang dilihat pengguna

- Di Durasi perjalanan: kolom pencarian yang memberi saran alamat saat mengetik.
- Di Titik saya: kolom `alamat` di CSV diterima sebagai pengganti latitude dan longitude. Alamat yang tidak ditemukan atau meragukan ditandai untuk diperiksa sebelum rute disusun.

## Cara mengerjakan

Pakai [NYC GeoSearch](https://geosearch.planninglabs.nyc), layanan pemerintah kota. Sudah dicoba pada Desember 2026: gratis, tanpa kunci, dan bisa dipanggil dari browser.

```
https://geosearch.planninglabs.nyc/v2/autocomplete?text=350%205th%20ave&size=5
https://geosearch.planninglabs.nyc/v2/search?text=wall%20street&size=1
```

Jawabannya GeoJSON dengan koordinat `[lon, lat]`. Namanya ada di `properties.label`.

1. Pencarian saat mengetik: komponen browser kecil dengan jeda sekitar 300 milidetik.
2. Alamat dari CSV: modul baru `planner/alamat.py`, dipanggil satu per satu dengan batas waktu dan cache.
3. Koordinat hasil tetap diperiksa dengan `in_service_area`.

## Batasan

- Hanya mencakup New York City, sesuai dengan wilayah aplikasi.
- Alamat dikirim ke layanan luar. Beri tahu pengguna di dekat kolomnya.
- Bila layanan mati, cara lama dengan koordinat harus tetap bekerja.

## Syarat selesai

- [ ] Satu CSV berisi alamat dan satu CSV berisi koordinat sama-sama bisa dipakai.
- [ ] Alamat yang gagal disebutkan barisnya.
- [ ] Tes memakai jawaban tiruan, tidak memanggil layanan asli.
