# Pengetahuan dasar

Istilah, data, dan angka yang perlu dipahami sebelum mengubah perhitungan. Penjelasan lengkapnya ada di [03 · Model durasi](../03-model-durasi.md) dan [04 · Penyusunan rute](../04-penyusunan-rute.md).

## Istilah

| Istilah | Arti di proyek ini |
|---|---|
| Depot | Tempat semua kendaraan berangkat dan kembali |
| Titik | Satu lokasi yang harus dikunjungi |
| Waktu di jalan | Jumlah waktu berkendara semua kendaraan, tanpa waktu bongkar |
| Waktu selesai | Lama sampai kendaraan terakhir kembali, termasuk bongkar |
| Waktu bongkar | Lama berhenti di setiap titik |
| Cara manual | Pembanding: bagi wilayah menurut arah, lalu selalu ke titik terdekat |
| Zona | Satu dari 15 wilayah, hanya dipakai untuk pilihan depot |
| Muatan | Jumlah barang di satu titik, dalam satuan apa pun yang dipakai konsisten |
| Jam buka dan tutup | Jam paling awal dan paling akhir kendaraan mulai melayani |
| Titik dilewati | Titik yang tidak muat dalam jam kerja, jam titik, muatan, atau batas kendaraan |

Masalahnya dikenal sebagai *Vehicle Routing Problem* (VRP). Dengan jendela waktu disebut VRPTW, dengan batas muatan disebut CVRP. Istilah ini berguna saat mencari referensi, tetapi tidak dipakai di layar.

## Data

- **Asal:** perjalanan taksi kuning New York City, Januari sampai Juni 2016, dari dataset [NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration).
- **Yang ada di repo:** model jadi, 15 pusat zona, dan 19.989 titik jemput untuk contoh. Data latihnya tidak ada.
- **Yang dibuang saat pelatihan:** durasi dan kecepatan yang mustahil, serta tiga hari badai salju. Rinciannya di [03 · Model durasi](../03-model-durasi.md#data-yang-dibuang).
- **Wilayah:** latitude 40.49 sampai 40.92 dan longitude -74.27 sampai -73.68. Di luar itu model tidak punya contoh, jadi ditolak.

## Cara model membaca satu perjalanan

- Fiturnya selalu dibuat oleh `trip_features`, urutannya ada di `FEATURES`.
- Hasil model berupa logaritma. Ubah ke detik dengan `expm1`.
- Jarak yang dipakai adalah garis lurus dan jarak menurut blok jalan, bukan jarak jalan sebenarnya.
- Durasi satu perjalanan adalah waktu yang biasa. Jadwal rute memakai rata-rata, 3,9% lebih lama.

## Angka yang boleh ditulis

| Angka | Asalnya |
|---|---|
| 1.143.383 perjalanan latih, 216.155 perjalanan uji | `artifacts/akurasi_model.json` |
| Meleset rata-rata 2,79 menit, RMSLE 0,299, R² 0,81 | `artifacts/akurasi_model.json`, model yang dipakai aplikasi |
| 5 sampai 36% lebih cepat (50 titik, 4 kendaraan) | Enam percobaan, dibandingkan cara manual |
| Jarak jalan 1,5 kali garis lurus | 324 ruas rute contoh dari OSRM |
| 2 jam 54 menit dibanding 3 jam 56 menit | Contoh di Beranda, tersimpan di `static/beranda.json` |

Semua penghematan adalah perkiraan model, bukan hasil pengantaran sungguhan. Jangan menulis "jutaan data" atau "akurat" tanpa ukuran.

## Layanan luar

| Layanan | Dipakai untuk | Dipanggil dari | Bila mati |
|---|---|---|---|
| CARTO | Gambar peta | Browser | Latar polos, rute tetap tampil |
| OSRM | Bentuk jalan | Browser | Garis lurus, jadwal tidak berubah |
| NYC GeoSearch | Alamat menjadi koordinat | Browser untuk saran, server untuk kolom `alamat` | Alamat tidak bisa dicari, koordinat tetap bisa dipakai |
| Google Maps | Tautan navigasi | Hanya saat diklik | Tidak ada pengaruh |

OSRM hanya dipakai untuk gambar. Lama perjalanan selalu berasal dari model.
