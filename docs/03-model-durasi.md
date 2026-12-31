# 03 · Model durasi

## Dari data ke perkiraan

Model XGBoost dengan 500 pohon mempelajari 1.143.383 perjalanan taksi kuning New York City dari paruh pertama 2016.

Yang dilihat model:

| Kelompok | Isi | Peran di seluruh model |
|---|---|---|
| Jarak | Jarak garis lurus dan jarak menurut blok jalan | 75% |
| Arah dan jalur | Arah perjalanan, panjangnya di sepanjang avenue dan street, dan titik tengahnya | 9% |
| Jam berangkat | 0 sampai 23 | 7% |
| Lokasi tujuan | Koordinat | 5% |
| Hari | Senin sampai Minggu | 3% |
| Lokasi jemput | Koordinat | 2% |

Persentase dibulatkan, jadi jumlahnya bisa tidak tepat 100.

Jalan di Manhattan miring 29 derajat dari utara. Jarak menurut blok dihitung mengikuti kemiringan itu, dan ternyata menjadi petunjuk terkuat bagi model.

## Data yang dibuang

| Yang dibuang | Alasan |
|---|---|
| Durasi di bawah 1 menit atau di atas 3 jam | Hampir selalu argo yang salah dinyalakan |
| Kecepatan di bawah 0,5 atau di atas 110 km per jam | Argo lupa dimatikan, atau posisi GPS yang salah |
| Jemput dan tujuan di tempat yang sama | Durasinya tidak bisa ditebak dari letaknya |
| 23 sampai 25 Januari 2016, hanya dari data latih | Badai salju, hampir tidak ada yang bisa lewat |

## Seberapa akurat

Diukur pada 216.155 perjalanan yang tidak dipakai melatih:

| Ukuran | Nilai | Artinya |
|---|---|---|
| Rata-rata meleset | 2,79 menit | Rata-rata selisih dengan durasi sebenarnya |
| Meleset di tengah | 1,71 menit | Separuh perjalanan meleset kurang dari ini |
| RMSLE | 0,299 | Selisih dalam perbandingan |
| R² | 0,81 | Porsi keragaman durasi yang bisa dijelaskan |
| Total waktu | 1,000 | Jumlah waktu perkiraan dibagi waktu sebenarnya, setelah koreksi jadwal |

Angka ini tersimpan di `artifacts/akurasi_model.json` dan ditampilkan langsung di halaman Cara kerja.

Dibandingkan dengan model sebelumnya pada 186.722 perjalanan yang sama, yang belum pernah dilihat keduanya:

| Ukuran | Model lama | Model sekarang |
|---|---|---|
| RMSLE | 0,312 | 0,299 |
| Rata-rata meleset | 2,90 menit | 2,79 menit |
| Total waktu jadwal | 4% terlalu cepat | Sesuai |

Sisa galatnya sebagian besar berasal dari hal yang tidak tercatat di data, misalnya lampu merah, macet mendadak, dan pilihan jalan sopir.

## Rentang perkiraan

Rentang di halaman Durasi perjalanan memuat 8 dari 10 perjalanan. Lebarnya mengikuti jarak, karena perjalanan pendek lebih sulit ditebak:

| Jarak lurus | Batas bawah | Batas atas |
|---|---|---|
| 0,4 km | 0,51 kali | 2,2 kali |
| 2,7 km | 0,75 kali | 1,4 kali |
| 20 km | 0,79 kali | 1,3 kali |

Pada data uji, 80,8% perjalanan memang berada di dalamnya.

## Waktu untuk jadwal rute

Untuk satu perjalanan, model memberi waktu yang biasa terjadi. Untuk jadwal, yang dibutuhkan adalah rata-rata, karena banyak ruas dijumlahkan. Rata-rata selalu lebih lama, sebab sesekali jalan macet parah. Karena itu semua waktu di jadwal rute dikalikan 1,039.

Akibatnya, perjalanan yang sama bisa terlihat sekitar 4% lebih lama di Rute armada daripada di Durasi perjalanan. Itu disengaja.

## Pengaruh tiap faktor

Grafik di halaman Durasi perjalanan memakai nilai SHAP bawaan XGBoost. Model bekerja pada skala logaritma, jadi pengaruhnya saling dikalikan. Contoh: jarak +100% dan jam +20% membuat perjalanan 2 × 1,2 = 2,4 kali perjalanan rata-rata.

## Yang belum diperhitungkan

- Kondisi hari ini: macet mendadak, penutupan jalan, dan cuaca.
- Perubahan lalu lintas sejak 2016.
- Jenis kendaraan selain taksi.

## Melatih ulang

1. Unduh `train.csv` dari dataset [NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration) di Kaggle. Simpan di luar repo, ukurannya sekitar 200 MB.
2. Jalankan `python scripts/latih_model.py lokasi/train.csv`. Butuh sekitar 5 sampai 10 menit. Skrip ini melatih, mengukur, lalu menulis `duration_model.ubj` dan `akurasi_model.json`.
3. Ikuti [resep Mengganti model](konteks/resep.md#mengganti-model).

Fitur dibuat oleh `trip_features` di `planner/predictor.py`, baik saat melatih maupun saat aplikasi berjalan. Ubah di sana, bukan di skrip pelatihan.

Notebook dan laporan di `riset/` adalah catatan penelitian awal. Aplikasi tidak memakainya, dan model pertamanya sudah dihapus karena digantikan model ini.
