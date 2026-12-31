# Pengamanan API

## Tujuan

API bisa dibuka untuk umum tanpa mudah disalahgunakan. Sekarang siapa pun bisa meminta pencarian 10 detik berulang kali.

## Cara mengerjakan

1. Kunci akses di header `X-API-Key`. Simpan hash-nya di variabel lingkungan, dan bandingkan dengan `hmac.compare_digest`.
2. Batasi jumlah permintaan per kunci. `/v1/routes` lebih ketat daripada `/v1/duration`.
3. Batasi pencarian rute yang berjalan bersamaan sesuai jumlah inti prosesor. Selebihnya dijawab 503 dengan `Retry-After`.
4. Batasi ukuran isi permintaan di Nginx atau Caddy.
5. `/health` tetap terbuka.

## Batasan

Tanpa kunci yang diatur, API tetap berjalan seperti sekarang supaya mudah dipakai di komputer sendiri. Jangan menulis kunci di repo.

## Syarat selesai

- [ ] Tes untuk kunci benar, salah, kosong, dan permintaan yang melewati batas.
- [ ] `docs/05-api.md` menjelaskan cara membuat dan mengganti kunci.
