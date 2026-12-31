# Ukur akurasi model

## Tujuan

Mengetahui galat model yang benar-benar dipakai aplikasi. Angka yang tampil sekarang berasal dari percobaan lain di notebook.

## Cara mengerjakan

1. Unduh `train.csv` dari [NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration). Berkasnya besar, jadi jangan di-commit.
2. Tulis `scripts/ukur_model.py` yang memakai `DurationPredictor.predict`, supaya yang diuji sama dengan yang dipakai aplikasi.
3. Terapkan penyaringan yang sama: durasi 1 menit sampai 6 jam, dan titik di dalam wilayah.
4. Hitung RMSLE, galat rata-rata, dan galat tengah. Pisahkan menurut jarak, jam, dan hari.
5. Hitung berapa persen perjalanan yang benar-benar berada di rentang wajar.

## Batasan

Model dilatih dengan 198.520 baris dari berkas yang sama, dan baris mana saja tidak tercatat pasti. Hasil pengukuran bisa terlihat sedikit lebih baik dari kenyataan. Cara yang bersih adalah melatih ulang dengan data uji yang dipisahkan sejak awal, misalnya Juni 2016.

## Syarat selesai

- [ ] Hasil dan cara menghitungnya tercatat di `docs/03-model-durasi.md`.
- [ ] Halaman Cara kerja memakai angka baru dan tidak lagi menyebut percobaan lain.
- [ ] `LOG_ERROR` mengikuti RMSLE yang terukur.
