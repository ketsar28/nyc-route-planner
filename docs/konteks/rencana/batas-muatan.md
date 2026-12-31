# Batas muatan

## Tujuan

Setiap titik punya jumlah barang dan setiap kendaraan punya kapasitas. Sekarang hanya ada batas jumlah titik yang sama untuk semua kendaraan.

## Yang dilihat pengguna

- Kolom `muatan` di tabel titik dan CSV, boleh kosong dan dianggap 1.
- Tabel armada kecil di **Aturan lain** untuk mengisi kapasitas tiap kendaraan.
- Hasil menampilkan muatan terpakai per kendaraan, misalnya 60 dari 70.

## Cara mengerjakan

Sudah dicoba: kapasitas 70, 70, dan 60 memuat 20 titik berisi 10. Dengan kapasitas 50 per kendaraan, 5 titik dilaporkan dilewati.

```python
load = routing.RegisterUnaryTransitVector([0, *muatan_per_titik])
routing.AddDimensionWithVehicleCapacity(load, 0, kapasitas_per_kendaraan, True, "Muatan")
```

Nilainya harus bilangan bulat. Untuk berat pecahan, simpan dalam gram atau kalikan 100.

## Batasan

- Cara manual harus ikut batas muatan, atau perbandingannya disembunyikan.
- Satuan tidak ditentukan aplikasi. Pengguna memakai satuan yang sama di semua titik.

## Syarat selesai

- [ ] Muatan tiap kendaraan tidak melebihi kapasitasnya.
- [ ] Titik yang muatannya lebih besar dari semua kendaraan langsung diberi tahu.
- [ ] CSV tanpa kolom `muatan` tetap bekerja.
