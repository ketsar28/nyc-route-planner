# Keahlian yang dibutuhkan

Bidang yang perlu dikuasai untuk tiap jenis pekerjaan, aturan khusus di proyek ini, dan rujukan resminya. Baca hanya bagian yang sesuai dengan pekerjaannya.

## 1. Aplikasi Streamlit

**Untuk:** halaman, pengaturan, tabel, dan tema.

- Versi minimal 1.67. Selalu periksa dokumentasi versi yang terpasang, karena nama parameter sering berubah.
- Setiap interaksi menjalankan ulang seluruh halaman. Perhitungan berat harus lewat cache.
- Pakai komponen bawaan lebih dulu. CSS tambahan hanya bila tidak ada pengaturannya.
- Navigasi memakai `st.navigation`, bukan folder `pages/`.

Rujukan: https://docs.streamlit.io

## 2. Komponen browser

**Untuk:** peta, pemutar, dan kotak unggah.

- Memakai Custom Components v2: HTML, CSS, dan JavaScript biasa, tanpa proses build.
- Fungsi utama dipanggil ulang setiap halaman berjalan. Simpan keadaan di `WeakMap` dan bersihkan pada fungsi yang dikembalikan.
- Kirim kejadian ke Python dengan `setTriggerValue`.
- Isi dari pengguna ditulis dengan `textContent`, bukan `innerHTML`.

Rujukan: https://docs.streamlit.io/develop/concepts/custom-components dan https://maplibre.org/maplibre-gl-js/docs

## 3. Penyusunan rute

**Untuk:** aturan baru seperti beberapa depot atau jam istirahat.

- Setiap aturan yang bertambah sepanjang rute ditulis sebagai *dimension* di OR-Tools.
- Semua nilai harus bilangan bulat, dan waktu dalam detik.
- Titik boleh dilewati lewat *disjunction*. Aturan baru tidak boleh membuat seluruh rencana gagal.
- Pencarian dibatasi waktu, jadi hasil bisa sedikit berbeda tiap kali.
- Aturan baru juga harus dipatuhi `polish.py`, atau tahap itu dilewati seperti pada titik yang punya jam.
- Cara manual harus ikut aturan yang sama, atau perbandingannya disembunyikan.

Rujukan: https://developers.google.com/optimization/routing

## 4. Model dan data

**Untuk:** melatih ulang, mengukur akurasi, dan menambah faktor.

- Pisahkan data uji sebelum melihat hasil. `scripts/latih_model.py` memakai 15% baris acak dengan nomor acak tetap, supaya hasil antar model bisa dibandingkan.
- Laporkan RMSLE, galat rata-rata dalam menit, dan galat per kelompok jarak.
- Simpan model dalam format bawaan XGBoost, bukan pickle.
- Setelah model berubah, perbarui semua tempat di [resep Mengganti model](resep.md#mengganti-model).

Rujukan: https://xgboost.readthedocs.io

## 5. REST API

**Untuk:** endpoint baru dan sambungan dengan sistem lain.

- Bentuk masukan memakai Pydantic dan menolak kolom yang tidak dikenal.
- Alamat diawali `/v1`. Perubahan yang merusak pemakai lama masuk ke `/v2`.
- Perhitungan tetap di `planner/`. Endpoint hanya memeriksa masukan dan menyusun jawaban.

Rujukan: https://fastapi.tiangolo.com

## 6. Pengujian

**Untuk:** semua perubahan.

- Memakai pytest, `AppTest` untuk halaman, dan Playwright untuk browser.
- Tes tidak boleh memanggil layanan luar.
- Uji aturan, bukan angka persis hasil pencarian rute.

Rujukan: [06 · Pengujian](../06-pengujian.md)

## 7. Tampilan dan tulisan

**Untuk:** semua yang terlihat pengguna. Ikuti [tampilan.md](tampilan.md).

## 8. Rilis

**Untuk:** server sendiri, Streamlit Cloud, Docker, dan GitHub Actions. Ikuti [07 · Panduan operasional](../07-panduan-operasional.md).
