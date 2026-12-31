# 07 · Panduan operasional

## Alamat penting

| Bagian | Alamat |
|---|---|
| Aplikasi | https://nyc-route-planner.streamlit.app |
| Kode | https://github.com/ketsar28/nyc-route-planner |
| Pengelolaan aplikasi | https://share.streamlit.io |

## Merilis perubahan

Streamlit Community Cloud mengikuti branch `main`. Setiap push langsung dirilis.

```bash
pytest
git push origin main
```

Tunggu beberapa menit, lalu buka aplikasinya. Bila `requirements.txt` berubah, prosesnya lebih lama karena paket dipasang ulang.

## Mundur ke versi sebelumnya

```bash
git revert <kode-commit>
git push origin main
```

## Memasang dari awal di Streamlit Cloud

1. Masuk ke https://share.streamlit.io dengan akun GitHub.
2. Pilih **Create app**, lalu repo `ketsar28/nyc-route-planner` dan branch `main`.
3. Isi **Main file path** dengan `nyc_app.py`.
4. Di **Advanced settings**, pilih Python 3.13. Versi terendah yang didukung adalah 3.11.
5. Tekan **Deploy**. Tidak ada secret yang perlu diisi.

Versi Python tidak bisa diganti setelah aplikasi dibuat. Untuk menggantinya, hapus aplikasinya lalu buat lagi dengan alamat yang sama.

## Menjalankan dengan Docker

```bash
docker compose up --build        # web di 8501, API di 8000
docker compose up --build web    # hanya aplikasi web
docker compose logs -f
docker compose down
```

Di server sendiri, taruh Nginx atau Caddy di depannya untuk HTTPS. Aplikasi web memakai WebSocket, jadi proxy harus meneruskan header `Upgrade`.

## Mengatasi gangguan

| Gejala | Sebab yang mungkin | Yang dilakukan |
|---|---|---|
| Tulisan "This app has gone to sleep" | Lama tidak dikunjungi | Tekan tombol untuk membangunkannya, tunggu sekitar satu menit |
| Pesan kesalahan setelah rilis | Paket gagal dipasang atau versi Python terlalu lama | Buka **Manage app** di kanan bawah dan baca log |
| Tampilan masih yang lama | Rilis belum selesai atau tersimpan di browser | Tunggu, lalu muat ulang dengan Ctrl+F5 |
| Rute tampil tanpa gambar jalan | CARTO tidak terjangkau | Coba jaringan lain. Jadwal dan rute tetap benar |
| Kota 3D di Beranda berganti gambar diam | Browser tanpa WebGL | Tidak perlu tindakan, isinya tetap lengkap |
| Peta tidak tampil sama sekali | Browser tanpa WebGL | Coba browser lain. Jadwal tetap tersedia |
| Rute berupa garis lurus | OSRM sedang sibuk atau pilihannya mati | Nyalakan **Gambar mengikuti jalan** atau coba lagi nanti |
| Banyak titik dilewati | Aturannya terlalu ketat | Baca alasannya di layar, lalu tambah kendaraan atau longgarkan aturannya |
| Alamat tidak ditemukan | Penulisannya kurang lengkap | Tambahkan nama borough, misalnya `Brooklyn`, atau isi koordinatnya |
| Pencarian alamat tidak bisa dihubungi | NYC GeoSearch sedang mati | Tunggu, atau isi koordinat langsung. Bagian lain tetap berjalan |
| Port 8501 sudah dipakai | Ada program lain | Tambahkan `--server.port 8502` |

## Perawatan

- **Paket Python:** perbarui batas versi di `requirements*.txt`, jalankan semua tes, baru push.
- **Pustaka peta:** ganti `static/maplibre-gl.js` dan `.css` dari rilis yang sama, lalu jalankan tes browser.
- **Layanan peta:** CARTO, OSRM, dan NYC GeoSearch dipakai lewat layanan publik gratis. Untuk pemakaian komersial atau ramai, baca syaratnya atau pasang server OSRM sendiri.
