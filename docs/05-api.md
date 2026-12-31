# 05 · REST API

API menghitung hal yang sama dengan aplikasi web. API ini dijalankan sendiri; versi publik di Streamlit Cloud hanya berisi aplikasi web.

## Menjalankan

```bash
pip install -r requirements-api.txt
uvicorn api.main:app --port 8000
```

Atau `docker compose up --build api`. Halaman untuk mencoba setiap endpoint ada di http://localhost:8000/docs.

## Daftar endpoint

| Metode | Alamat | Kegunaan |
|---|---|---|
| GET | `/health` | Memastikan layanan hidup |
| GET | `/v1/places` | Tempat terkenal dan pusat zona beserta koordinatnya |
| POST | `/v1/duration` | Durasi satu perjalanan |
| POST | `/v1/routes` | Menyusun rute armada |

Hari ditulis sebagai angka: 0 = Senin sampai 6 = Minggu. Jam memakai 0 sampai 23. Koordinat harus di New York City: latitude 40.49 sampai 40.92, longitude -74.27 sampai -73.68.

## Durasi satu perjalanan

```bash
curl -X POST http://localhost:8000/v1/duration \
  -H "Content-Type: application/json" \
  -d '{"start": {"latitude": 40.758, "longitude": -73.9855},
       "end": {"latitude": 40.6413, "longitude": -73.7781},
       "hour": 17, "day": 0}'
```

Jawaban, dengan angka dibulatkan:

```json
{
  "seconds": 3752.1,
  "likely_seconds": [2975.4, 4851.5],
  "distance_km": 21.8,
  "factors": {
    "Jarak": 333.9,
    "Jam berangkat": 25.7,
    "Hari": -4.4,
    "Lokasi jemput": 1.7,
    "Lokasi tujuan": 3.6,
    "Arah dan jalur": 4.8
  },
  "hourly_seconds": [1899.0, 1799.6, 1755.4]
}
```

- `likely_seconds`: rentang yang memuat 8 dari 10 perjalanan sejauh itu.
- `distance_km`: jarak garis lurus, bukan jarak jalan.
- `factors`: pengaruh dalam persen. Nilai 25,7 berarti membuat perjalanan 25,7% lebih lama. Pengaruhnya saling dikalikan.
- `hourly_seconds`: durasi untuk jam 0 sampai 23. Contoh di atas dipotong menjadi tiga nilai.

## Menyusun rute

```bash
curl -X POST http://localhost:8000/v1/routes \
  -H "Content-Type: application/json" \
  -d '{"depot": {"latitude": 40.7484, "longitude": -73.9857},
       "stops": [
         {"name": "Toko A", "latitude": 40.7614, "longitude": -73.9776, "opens": "09.30"},
         {"name": "Toko B", "latitude": 40.7061, "longitude": -74.0087, "load": 3},
         {"name": "Toko C", "latitude": 40.7794, "longitude": -73.9632}],
       "vehicles": 2, "capacities": [4, 4], "hour": 9, "day": 1, "search_seconds": 0.5}'
```

| Kolom | Isi | Awal |
|---|---|---|
| `depot` | Titik berangkat dan kembali | Wajib |
| `stops` | 2 sampai 100 titik, lihat tabel berikutnya | Wajib |
| `vehicles` | 1 sampai 20 | 4 |
| `hour`, `day` | Waktu berangkat | 9, 1 |
| `service_minutes` | Waktu bongkar per titik, 0 sampai 120 | 5 |
| `shift_hours` | Batas jam kerja, 1 sampai 16 | 8 |
| `max_stops` | Batas titik per kendaraan | Tanpa batas |
| `capacities` | Muatan tiap kendaraan, sebanyak `vehicles` | Tanpa batas |
| `goal` | `seimbang` atau `hemat` | `seimbang` |
| `search_seconds` | Lama pencarian, 0,1 sampai 10 detik | 2 |

Isi setiap titik di `stops`:

| Kolom | Isi | Awal |
|---|---|---|
| `latitude`, `longitude` | Koordinat di New York City | Wajib |
| `name` | Nama, paling panjang 80 huruf | Kosong |
| `load` | Muatan, bilangan bulat | 1 |
| `opens`, `closes` | Jam paling awal dan paling akhir mulai dilayani, misalnya `"13.30"` | Bebas |

Jawaban:

```json
{
  "drive_seconds": 6489,
  "finish_seconds": 3834,
  "routes": [
    {
      "vehicle": 0,
      "drive_seconds": 3255,
      "duration_seconds": 3555,
      "visits": [
        {"stop": 1, "name": "Toko B", "arrival_seconds": 1516, "departure_seconds": 1816, "wait_seconds": 0}
      ]
    },
    {
      "vehicle": 1,
      "drive_seconds": 3234,
      "duration_seconds": 3834,
      "visits": [
        {"stop": 2, "name": "Toko C", "arrival_seconds": 1319, "departure_seconds": 1619, "wait_seconds": 0},
        {"stop": 0, "name": "Toko A", "arrival_seconds": 2654, "departure_seconds": 2954, "wait_seconds": 0}
      ]
    }
  ],
  "skipped": [],
  "skip_reasons": [],
  "comparison": {
    "manual_drive_seconds": 6605,
    "manual_finish_seconds": 5565,
    "drive_saving_percent": 1.8,
    "finish_saving_percent": 31.1
  }
}
```

- `stop` adalah urutan titik di permintaan, mulai dari 0.
- `arrival_seconds` dihitung sejak berangkat dari depot.
- `wait_seconds`: lama menunggu sampai titiknya buka.
- `skipped` berisi titik yang tidak muat, dan `skip_reasons` alasannya dengan urutan yang sama.
- `comparison` bernilai `null` bila ada titik yang dilewati, atau bila cara manual melanggar jam atau kapasitas.

API tidak mencari alamat. Ubah alamat menjadi koordinat lebih dulu, misalnya lewat [NYC GeoSearch](https://geosearch.planninglabs.nyc).

## Kesalahan

Masukan yang salah dijawab dengan status 422, disertai letak dan sebabnya:

```json
{"detail": [{"type": "greater_than_equal", "loc": ["body", "depot", "latitude"], "msg": "Input should be greater than or equal to 40.49"}]}
```

Kolom yang tidak dikenal juga ditolak, supaya salah ketik tidak terlewat.

## Sebelum dibuka ke internet

API ini belum punya login atau pembatasan jumlah permintaan. Satu permintaan rute bisa memakai prosesor sampai 10 detik, jadi pasang keduanya di depan API sebelum membukanya untuk umum.
