# 09 · Keamanan

Aplikasi ini tidak punya akun, database, maupun kunci rahasia. Yang perlu dijaga adalah server supaya tetap menjawab, dan pengunjung supaya tidak dirugikan oleh isi berkas orang lain.

## Perlindungan yang ada

| Ancaman | Perlindungan | Letak |
|---|---|---|
| Berkas atau teks sangat besar | Batas 200 KB diperiksa di browser dan di server, pesan WebSocket paling besar 5 MB | `planner/stops.py`, `.streamlit/config.toml` |
| Teks yang membuat pembacaan macet | Baris paling panjang 2.000 huruf, dan pembacaannya tidak memakai pola yang bisa melambat | `planner/stops.py` |
| Excel yang mengembang saat dibuka | Isi setelah dibuka paling besar 5 MB | `planner/stops.py` |
| Excel berisi entitas XML berantai | Ditolak oleh defusedxml, yang dipakai otomatis oleh openpyxl | `requirements.txt` |
| Nama titik berisi HTML, tautan, atau gambar luar | Selalu tampil sebagai teks | `ui/teks.py`, `ui/jadwal.py`, dan `textContent` di komponen |
| Rumus tersembunyi di hasil unduhan | Nama berawalan `=`, `+`, `-`, atau `@` disimpan sebagai teks | `planner/export.py` |
| Huruf tak terlihat di nama titik, misalnya pembalik arah tulisan | Dibuang saat daftar dibaca, di aplikasi dan di API | `clean_name` di `planner/stops.py` |
| Isi kiriman browser yang dipalsukan | Koordinat, jam, dan berkas diperiksa lagi di server. Yang bukan koordinat atau berkas sah diabaikan atau ditolak dengan pesan | `ui/penjaga.py` |
| Angka di luar batas, dari tombol maupun alamat halaman | Kembali ke nilai bawaan | Batas di setiap kolom pada `app_pages/` |
| Banyak pencarian rute sekaligus | Paling banyak dua berjalan bersamaan, sisanya menunggu lalu diminta mencoba lagi | `planner/service.py` |
| Satu orang menghabiskan kemampuan server | Dijatah per alamat internet: 40 pencarian rute tiap 5 menit dan 500 alamat tiap 10 menit | `ui/penjaga.py`, `planner/limits.py` |
| Layanan alamat memblokir server karena terlalu sering dipakai | Paling banyak dua daftar alamat dicari bersamaan | `planner/addresses.py` |
| Rincian kesalahan bocor ke pengunjung | Hanya pesan umum yang tampil, rinciannya ada di log | `.streamlit/config.toml` |
| Celah pada paket Python | Diperiksa pip-audit pada setiap push dan setiap Senin | `.github/workflows/uji.yml` |
| Rahasia ikut ke repo | `.env`, `secrets.toml`, dan berkas kunci diabaikan git dan Docker | `.gitignore`, `.dockerignore` |

## Perlindungan di server sendiri

- Aplikasi hanya bisa dibuka lewat Nginx dengan HTTPS. Port aslinya terikat ke `127.0.0.1`.
- Kontainer berjalan tanpa hak root, tanpa hak istimewa, dan tidak bisa menulis ke berkasnya sendiri.
- CPU, memori, dan jumlah proses dibatasi supaya aplikasi lain di server yang sama tidak terganggu.
- Nginx hanya melayani alamat yang terdaftar. Pencarian `.env`, `.git`, atau `wp-login.php` dan alamat internal Streamlit dijawab 404 tanpa sampai ke aplikasi.
- Hanya permintaan `GET` dan `HEAD` yang diterima. Sambungan dari situs lain ditolak.
- Nginx membatasi jumlah permintaan, sambungan baru, dan sambungan terbuka per alamat. Batas sambungan totalnya menjaga aplikasi lain di server yang sama.
- Nginx mengirim header keamanan. Content Security Policy hanya mengizinkan browser menghubungi server ini, CARTO, OSRM, dan NYC GeoSearch.

Pengaturannya ada di `infra/`.

## Jatah per pengunjung

Alamat pengunjung dibaca dari header `X-Real-IP` yang ditulis Nginx. Nilai yang dikirim pengunjung sendiri selalu ditimpa, jadi tidak bisa dipalsukan. Tanpa Nginx, misalnya di komputer sendiri atau di Streamlit Cloud, header itu tidak dikirim dan jatahnya tidak berlaku.

Catatan jatah hanya ada di memori dan hilang saat aplikasi dinyalakan ulang. Pengguna internet seluler bisa berbagi satu alamat, jadi jangan membuat jatahnya terlalu kecil.

## Yang sengaja tidak dipasang

- **Pemblokiran alamat secara otomatis.** Banyak pengguna HP memakai satu alamat bersama, sehingga satu orang usil bisa membuat pengunjung lain ikut terblokir. Permintaan anehnya sudah ditolak tanpa itu.
- **Content Security Policy tanpa `unsafe-inline` dan `unsafe-eval`.** Streamlit membutuhkan keduanya untuk menjalankan komponen. Gantinya, teks pengguna tidak pernah dimasukkan sebagai HTML.

## Data pengunjung

- Daftar titik hanya disimpan di memori, paling lama satu jam, dan tidak ditulis ke disk.
- Koordinat dikirim ke OSRM bila **Gambar mengikuti jalan** menyala. Untuk titik sendiri, pilihan itu mati sejak awal.
- Alamat yang dicari dikirim ke NYC GeoSearch.
- Tidak ada pelacak maupun iklan.

## Yang belum

- REST API belum punya kunci akses, jadi jangan dibuka untuk umum. Rencananya di [pengamanan-api](konteks/rencana/pengamanan-api.md).
- Pillow 13.0.0 punya celah CVE-2026-137940 di fungsi hitung gambar. Aplikasi ini tidak menerima gambar dan tidak memakai fungsi itu. Perbarui begitu versi perbaikannya terbit, lalu hapus pengecualiannya di `uji.yml`.

## Bila mengubah kode

1. Teks dari pengguna yang masuk ke komponen Markdown Streamlit harus lewat `plain()`. Di HTML pakai `escape()`, di JavaScript pakai `textContent`.
2. Batas ukuran selalu diperiksa di Python, bukan hanya di JavaScript.
3. Nilai dari komponen browser lewat `picked_point()` atau pemeriksaan serupa sebelum dipakai.
4. Kolom angka selalu punya batas atas, termasuk yang jarang diisi.
5. Halaman baru ditambahkan ke daftar alamat di `infra/nginx.contoh.conf` dan di server. `tests/unit/test_infra.py` gagal bila lupa.
6. Kunci dan kata sandi tidak pernah ditulis di repo.
