# 07 · Panduan operasional

## Alamat penting

| Bagian | Alamat |
|---|---|
| Aplikasi | https://rute.ketsarali.my.id, di server sendiri |
| Cadangan | https://nyc-route-planner.streamlit.app, mengikuti branch `main` |
| Halaman pengenalan | https://ketsar28.github.io/nyc-route-planner/ setelah GitHub Pages dinyalakan |
| Kode | https://github.com/ketsar28/nyc-route-planner |
| Pengelolaan aplikasi | https://share.streamlit.io |

## Merilis perubahan

Alamat cadangan di Streamlit Community Cloud mengikuti branch `main`, jadi setiap push langsung dirilis di sana. Alamat utama dirilis dengan tanda versi, lihat [Server sendiri](#server-sendiri).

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

## Halaman pengenalan dan mesin pencari

Dinyalakan sekali saja oleh pemilik repo:

1. Di GitHub, buka **Settings > Pages**, lalu pilih **Source: GitHub Actions**.
2. Buka **Actions > Situs > Run workflow**. Setelah selesai, halamannya ada di https://ketsar28.github.io/nyc-route-planner/.
3. Di halaman depan repo, tekan roda gigi di samping **About**. Isi deskripsi, alamat aplikasi, dan topik, misalnya `route-optimization`, `streamlit`, `xgboost`, `or-tools`, `new-york-city`.
4. Buka [Google Search Console](https://search.google.com/search-console), tambahkan alamat halaman pengenalan sebagai **URL prefix**, dan pilih verifikasi dengan berkas HTML. Taruh berkasnya di `situs/publik/` lalu push.
5. Setelah terverifikasi, kirim `sitemap.xml` di menu **Sitemaps**.

Setelah itu halamannya dirilis ulang otomatis setiap kali isinya berubah. Untuk melihatnya di komputer sendiri:

```bash
python scripts/buat_situs.py
python -m http.server 8080 --directory situs/hasil
```

Bila model diganti, perbarui juga gambar di `docs/gambar/` dan `situs/publik/`.

## Menjalankan dengan Docker

```bash
docker compose up --build        # web di 8501, API di 8000
docker compose up --build web    # hanya aplikasi web
docker compose logs -f
docker compose down
```

Keduanya hanya bisa dibuka dari komputer yang sama. Untuk server, ikuti bagian berikut.

## Server sendiri

Aplikasi berada di folder `~/nyc-route-planner`, di port 3400 yang hanya bisa diakses Nginx. Image dibuat dan diuji di GitHub, lalu server tinggal mengunduhnya.

**Merilis versi baru:**

1. Ubah `version` di `pyproject.toml` dan `api/main.py`, lalu commit dan push.
2. Setelah tes di GitHub hijau, beri tanda versi yang sama:

   ```bash
   git tag v2.3.1
   git push origin v2.3.1
   ```

3. Tunggu pekerjaan **Rilis** di tab **Actions** selesai.
4. Di server:

   ```bash
   cd ~/nyc-route-planner
   sed -i 's/^RUTE_TAG=.*/RUTE_TAG=2.3.1/' .env
   sudo docker compose pull
   sudo docker compose up -d --wait
   ```

Untuk mundur, isi `RUTE_TAG` dengan versi sebelumnya lalu jalankan dua perintah terakhir lagi.

**Memasang dari awal** (perlu Docker, Nginx, dan certbot):

1. Arahkan domain ke alamat server dengan catatan DNS jenis `A`.
2. Buat folder `~/nyc-route-planner` dan salin `infra/compose.yaml` ke dalamnya. Buat `.env` berisi `RUTE_TAG` dan `RUTE_DOMAIN`, lalu jalankan dua perintah terakhir di atas.
3. Salin `infra/nginx.contoh.conf` ke `/etc/nginx/sites-available/NAMA-DOMAIN` dan ganti `DOMAIN` di dalamnya. Lalu:

   ```bash
   sudo ln -s /etc/nginx/sites-available/NAMA-DOMAIN /etc/nginx/sites-enabled/
   sudo nginx -t && sudo systemctl reload nginx
   sudo certbot --nginx -d NAMA-DOMAIN --redirect
   ```

**Mengubah pengaturan Nginx:** certbot menambahkan baris HTTPS ke berkas di server, jadi jangan menimpanya begitu saja. Simpan salinannya, ubah bagian yang perlu, lalu periksa sebelum dipakai:

```bash
sudo cp /etc/nginx/sites-available/NAMA-DOMAIN ~/cadangan-nginx.conf
sudo nano /etc/nginx/sites-available/NAMA-DOMAIN
sudo nginx -t && sudo systemctl reload nginx
```

**Melihat percobaan masuk:** daftar alamat yang paling sering ditolak.

```bash
sudo awk '$9==404 || $9==405 || $9==429 {print $9, $7}' /var/log/nginx/rute.access.log | sort | uniq -c | sort -rn | head -20
```

Percobaan seperti `/.env` atau `/wp-login.php` datang dari program pemindai yang mencoba semua situs. Selama jawabannya 404, tidak ada yang perlu dilakukan.

**Melihat keadaan:** `sudo docker compose ps`, `sudo docker compose logs --tail 50`, dan `sudo docker stats --no-stream`.

## Mengatasi gangguan

| Gejala | Sebab yang mungkin | Yang dilakukan |
|---|---|---|
| Tulisan "This app has gone to sleep" | Lama tidak dikunjungi | Tekan tombol untuk membangunkannya, tunggu sekitar satu menit |
| Pesan kesalahan setelah rilis | Paket gagal dipasang atau versi Python terlalu lama | Buka **Manage app** di kanan bawah dan baca log |
| Tampilan masih yang lama | Rilis belum selesai atau tersimpan di browser | Tunggu, lalu muat ulang dengan Ctrl+F5 |
| Tampilan baru hanya terpasang sebagian | Streamlit Cloud masih memegang kode lama di memori, biasanya karena rilis masuk saat tidak ada pengunjung | Di https://share.streamlit.io, buka menu aplikasinya lalu pilih **Reboot** |
| Rute tampil tanpa gambar jalan | CARTO tidak terjangkau | Coba jaringan lain. Jadwal dan rute tetap benar |
| Kota 3D di Beranda berganti gambar diam | Browser tanpa WebGL | Tidak perlu tindakan, isinya tetap lengkap |
| Peta tidak tampil sama sekali | Browser tanpa WebGL | Coba browser lain. Jadwal tetap tersedia |
| Rute berupa garis lurus | OSRM sedang sibuk atau pilihannya mati | Nyalakan **Gambar mengikuti jalan** atau coba lagi nanti |
| Banyak titik dilewati | Aturannya terlalu ketat | Baca alasannya di layar, lalu tambah kendaraan atau longgarkan aturannya |
| Alamat tidak ditemukan | Penulisannya kurang lengkap | Tambahkan nama borough, misalnya `Brooklyn`, atau isi koordinatnya |
| Pencarian alamat tidak bisa dihubungi | NYC GeoSearch sedang mati | Tunggu, atau isi koordinat langsung. Bagian lain tetap berjalan |
| Halaman baru dijawab 404 di server | Alamatnya belum ada di daftar Nginx | Tambahkan ke `location` halaman, lihat **Mengubah pengaturan Nginx** |
| Pesan "Permintaan Anda terlalu banyak" | Jatah per pengunjung habis | Tunggu lima menit. Jatahnya diatur di `ui/penjaga.py` |
| Port 8501 sudah dipakai | Ada program lain | Tambahkan `--server.port 8502` |

## Perawatan

- **Tahun hak cipta:** tidak perlu diubah. Yang di kaki halaman berganti sendiri, dan `LICENSE` hanya memuat tahun pertama terbit.
- **Paket Python:** perbarui batas versi di `requirements*.txt`, jalankan semua tes, baru push.
- **Pustaka peta:** ganti `static/maplibre-gl.js` dan `.css` dari rilis yang sama, lalu jalankan tes browser.
- **Layanan peta:** CARTO, OSRM, dan NYC GeoSearch dipakai lewat layanan publik gratis. Untuk pemakaian komersial atau ramai, baca syaratnya atau pasang server OSRM sendiri.
