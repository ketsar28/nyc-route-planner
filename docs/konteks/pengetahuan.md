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
| Zona | Satu dari 15 kelompok wilayah hasil k-means |
| Jalur | Pasangan zona asal dan tujuan, 225 kemungkinan |
| Titik dilewati | Titik yang tidak muat dalam jam kerja atau batas kendaraan |

Masalahnya dikenal sebagai *Vehicle Routing Problem* (VRP). Dengan jendela waktu disebut VRPTW, dengan batas muatan disebut CVRP. Istilah ini berguna saat mencari referensi, tetapi tidak dipakai di layar.

## Data

- **Asal:** perjalanan taksi kuning New York City, Januari sampai Juni 2016, dari dataset [NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration).
- **Yang ada di repo:** model jadi, 15 pusat zona, dan 19.989 titik jemput untuk contoh. Data latihnya tidak ada.
- **Yang dibuang saat pelatihan:** perjalanan di bawah satu menit atau di atas enam jam.
- **Wilayah:** latitude 40.49 sampai 40.92 dan longitude -74.27 sampai -73.68. Di luar itu model tidak punya contoh, jadi ditolak.

## Cara model membaca satu perjalanan

- Urutan 13 kolom di `FEATURES` harus sama persis dengan saat pelatihan.
- Hasil model berupa logaritma. Ubah ke detik dengan `expm1`.
- Jarak yang dipakai adalah garis lurus, bukan jarak jalan.
- Nomor jalur mengikuti urutan abjad teks `"asal_tujuan"`, jadi `"10_2"` berada sebelum `"2_9"`.
- Nomor vendor dan jumlah penumpang selalu 1.

## Angka yang boleh ditulis

| Angka | Asalnya |
|---|---|
| 198.520 perjalanan | Jumlah baris saat pelatihan zona, tersimpan di `kmeans_model.pkl` |
| Galat 2,9 menit, RMSLE 0,31, R² 0,79 | Percobaan di notebook dengan 1,45 juta perjalanan, **bukan** model di aplikasi |
| 24 sampai 36% lebih cepat (50 titik, 4 kendaraan) | Percobaan dengan titik acak, dibandingkan cara manual |
| 2 jam 48 menit dibanding 3 jam 47 menit | Contoh di Beranda, tersimpan di `artifacts/cover.json` |

Semua penghematan adalah perkiraan model, bukan hasil pengantaran sungguhan. Jangan menulis "jutaan data" atau "akurat" tanpa ukuran.

## Layanan luar

| Layanan | Dipakai untuk | Dipanggil dari | Bila mati |
|---|---|---|---|
| CARTO | Gambar peta | Browser | Latar polos, rute tetap tampil |
| OSRM | Bentuk jalan | Browser | Garis lurus, jadwal tidak berubah |
| Google Maps | Tautan navigasi | Hanya saat diklik | Tidak ada pengaruh |

OSRM hanya dipakai untuk gambar. Lama perjalanan selalu berasal dari model.
