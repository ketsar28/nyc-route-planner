# Pengamanan API

## Tujuan

API bisa dibuka untuk umum tanpa mudah disalahgunakan. Sekarang paling banyak dua pencarian berjalan bersamaan, tetapi siapa pun masih bisa mengisi keduanya terus-menerus.

## Cara mengerjakan

1. Kunci akses di header `X-API-Key`. Simpan hash-nya di variabel lingkungan, dan bandingkan dengan `hmac.compare_digest`.
2. Batasi jumlah permintaan per kunci dengan `Quota` dari `planner/limits.py`. `/v1/routes` lebih ketat daripada `/v1/duration`.
3. Batas pencarian bersamaan sudah ada di `planner/service.py`. Sesuaikan jumlahnya dengan server API.
4. Batasi ukuran isi permintaan di Nginx atau Caddy.
5. `/health` tetap terbuka.

## Batasan

Tanpa kunci yang diatur, API tetap berjalan seperti sekarang supaya mudah dipakai di komputer sendiri. Jangan menulis kunci di repo.

## Syarat selesai

- [ ] Tes untuk kunci benar, salah, kosong, dan permintaan yang melewati batas.
- [ ] `docs/05-api.md` menjelaskan cara membuat dan mengganti kunci.
