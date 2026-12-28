# 03 · Model durasi

## Dari data ke perkiraan

Model XGBoost dengan 500 pohon mempelajari 198.520 perjalanan taksi kuning New York City dari paruh pertama 2016. Perjalanan di bawah satu menit atau di atas enam jam dibuang sebelum pelatihan.

Yang dilihat model:

| Kelompok | Isi | Peran di seluruh model |
|---|---|---|
| Jarak | Jarak garis lurus | 57% |
| Lokasi jemput | Koordinat dan zona | 15% |
| Lokasi tujuan | Koordinat dan zona | 13% |
| Arah dan jalur | Arah perjalanan dan pasangan zona | 7% |
| Jam berangkat | 0 sampai 23 | 6% |
| Hari | Senin sampai Minggu | 3% |

Persentase dibulatkan, jadi jumlahnya bisa tidak tepat 100.

Kota dibagi menjadi 15 zona berdasarkan kepadatan titik jemput. Model juga menerima nomor vendor dan jumlah penumpang. Keduanya selalu diisi 1 karena tidak relevan untuk pengantaran.

## Seberapa akurat

| Ukuran | Nilai | Artinya |
|---|---|---|
| Galat rata-rata | 2,9 menit | Rata-rata selisih dengan durasi sebenarnya |
| RMSLE | 0,31 | Selisih dalam perbandingan, dipakai untuk rentang wajar |
| R² | 0,79 | Porsi keragaman durasi yang bisa dijelaskan |

**Baca dengan hati-hati.** Angka ini berasal dari percobaan di [notebook riset](../riset/nyc_analysis.ipynb), diuji pada 20% data yang tidak dipakai melatih. Percobaan itu memakai 1,45 juta perjalanan dan pengaturan yang sedikit berbeda dari model di aplikasi. Akurasi model yang dipakai aplikasi belum diukur langsung, karena data latihnya tidak ada di repo ini.

Rentang wajar dihitung dengan membagi dan mengalikan perkiraan dengan 1,36, yaitu e pangkat 0,31.

## Pengaruh tiap faktor

Grafik di halaman Durasi perjalanan memakai nilai SHAP bawaan XGBoost. Model bekerja pada skala logaritma, jadi pengaruhnya saling dikalikan. Contoh: jarak +100% dan jam +20% membuat perjalanan 2 × 1,2 = 2,4 kali perjalanan rata-rata.

## Yang belum diperhitungkan

- Kondisi hari ini: macet mendadak, penutupan jalan, dan cuaca.
- Perubahan lalu lintas sejak 2016.
- Jenis kendaraan selain taksi.

## Perbaikan dari versi lama

- **Nomor jalur bergeser.** Berkas `label_encoder.pkl` hanya berisi 224 dari 225 pasangan zona. Akibatnya nomor jalur untuk 27% pasangan titik uji keliru, dan durasinya bisa meleset sampai 12%.
- **Titik yang sama diberi durasi 12,5 menit.** Sekarang hasilnya nol.

Sepuluh perjalanan acuan di `tests/unit/acuan_prediksi.json` memastikan format model yang baru memberi hasil yang sama dengan model aslinya.

## Melatih ulang

1. Siapkan `train.csv` dan `test.csv` dari dataset [NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration) di Kaggle, lalu taruh di `riset/`.
2. Jalankan `riset/nyc_analysis.ipynb`. Urutan kolom harus sama dengan `FEATURES` di `planner/predictor.py`.
3. Simpan model dan zona sebagai pickle di `riset/artefak-asli/`.
4. Jalankan `scripts/konversi_model.py`. Perintah lengkapnya ada di bagian atas berkas itu.
5. Perbarui `tests/unit/acuan_prediksi.json`, angka akurasi di dokumen ini, `LOG_ERROR` di `planner/predictor.py`, dan halaman Cara kerja.
