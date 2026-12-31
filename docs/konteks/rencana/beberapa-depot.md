# Beberapa depot

## Tujuan

Kendaraan bisa berangkat dari gudang yang berbeda.

## Cara mengerjakan

Sudah dicoba dan berhasil: OR-Tools menerima titik awal dan akhir untuk setiap kendaraan.

```python
manager = pywrapcp.RoutingIndexManager(size, vehicles, starts, ends)
```

Bagian yang berat adalah kode lain yang menganggap node 0 selalu depot:

- `DEPOT = 0`, `Route.nodes`, `build_route`, dan `manual_plan` di `planner/optimizer.py`,
- hubungan node dan nomor titik di `planner/export.py`, `api/main.py`, dan `ui/peta.py`,
- satu penanda depot di `ui/komponen/peta.js`.

Ganti dulu semua hitungan `node - 1` dengan satu fungsi bersama, pastikan semua tes tetap lolos, baru tambahkan depot kedua.

## Batasan

Setiap kendaraan kembali ke depot asalnya. Depot berbeda untuk pulang bisa menyusul.

## Syarat selesai

- [ ] Rencana dengan satu depot tidak berubah.
- [ ] Peta dan jadwal menyebut depot tiap kendaraan.
- [ ] API lama dengan satu `depot` tetap diterima.
