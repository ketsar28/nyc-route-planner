# Jendela waktu

## Tujuan

Titik bisa diberi jam, misalnya harus tiba antara pukul 13.00 dan 14.00.

## Yang dilihat pengguna

- Kolom `buka` dan `tutup` di tabel titik dan CSV, boleh kosong.
- Bila kendaraan datang terlalu awal, jadwal menampilkan waktu menunggu.
- Titik yang tidak mungkin dicapai tepat waktu disebutkan beserta alasannya.

## Cara mengerjakan

Sudah dicoba dengan matriks 20 titik dan berhasil. Dimensi `Time` di `optimize` sudah menghitung jam tiba, jadi cukup diberi batas:

```python
routing.AddDimension(schedule_index, settings.shift_seconds, settings.shift_seconds, True, "Time")
time = routing.GetDimensionOrDie("Time")
time.CumulVar(manager.NodeToIndex(node)).SetRange(opens, closes)
```

- Angka kedua adalah waktu tunggu yang diizinkan. Sekarang nilainya 0, sehingga kendaraan tidak bisa menunggu.
- `opens` dan `closes` dalam detik sejak berangkat dari depot, bukan jam dinding.
- `build_route` menghitung jadwal tanpa waktu tunggu. Ubah menjadi `arrival = max(tiba, opens)` dan simpan lama tunggunya di `Visit`.
- Peta dan linimasa membaca `arrival` dan `departure`. Tambahkan waktu tunggu supaya kendaraan tidak terlihat berjalan lambat.

## Batasan

Cara manual tidak mengenal jam. Bila ada jendela waktu, sembunyikan perbandingannya atau hitung titik yang terlambat di kedua cara.

## Syarat selesai

- [ ] Tanpa jendela waktu, hasilnya sama seperti sebelumnya.
- [ ] Tidak ada jam tiba di luar jendelanya.
- [ ] Jam tutup lebih awal daripada jam buka ditolak dengan nomor barisnya.
- [ ] API menerima kolom yang sama.
