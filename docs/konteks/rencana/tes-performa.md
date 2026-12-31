# Tes performa

**Ditunda oleh pemilik. Kerjakan hanya setelah ada persetujuan.**

## Tujuan

Mengetahui batas kemampuan aplikasi dan API sebelum dipakai banyak orang.

## Yang diukur

| Bagian | Pertanyaan |
|---|---|
| `POST /v1/duration` | Berapa permintaan per detik, dan berapa lama 95% permintaan selesai? |
| `POST /v1/routes` | Berapa permintaan bersamaan sebelum hasilnya memburuk? Pencarian dibatasi waktu, jadi prosesor yang sibuk membuat rute lebih jelek, bukan hanya lebih lambat |
| Halaman Rute armada | Berapa lama dari dibuka sampai peta tampil, di laptop dan HP? |
| Memori | Berapa pemakaian setelah 50 rencana berbeda? |

## Cara mengerjakan

1. Pakai Locust, karena sama-sama Python. Simpan di `tests/performa/`.
2. Jalankan terhadap Docker di komputer sendiri, bukan Streamlit Cloud.
3. Pastikan komputer tidak sedang menjalankan pekerjaan lain.
4. Catat spesifikasi komputer bersama hasilnya.

## Syarat selesai

- [ ] Hasil dan cara mengulanginya ada di `docs/06-pengujian.md`.
- [ ] Batas yang aman ditulis di `docs/07-panduan-operasional.md`.
