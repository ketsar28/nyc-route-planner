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
| Banyak pencarian rute sekaligus | Paling banyak dua berjalan bersamaan, sisanya menunggu lalu diminta mencoba lagi | `planner/service.py` |
| Rincian kesalahan bocor ke pengunjung | Hanya pesan umum yang tampil, rinciannya ada di log | `.streamlit/config.toml` |
| Celah pada paket Python | Diperiksa pip-audit pada setiap push dan setiap Senin | `.github/workflows/uji.yml` |
| Rahasia ikut ke repo | `.env`, `secrets.toml`, dan berkas kunci diabaikan git dan Docker | `.gitignore`, `.dockerignore` |

## Perlindungan di server sendiri

- Aplikasi hanya bisa dibuka lewat Nginx dengan HTTPS. Port aslinya terikat ke `127.0.0.1`.
- Kontainer berjalan tanpa hak root, tanpa hak istimewa, dan tidak bisa menulis ke berkasnya sendiri.
- CPU, memori, dan jumlah proses dibatasi supaya aplikasi lain di server yang sama tidak terganggu.
- Nginx membatasi jumlah permintaan dan sambungan per alamat, serta mengirim header keamanan. Content Security Policy hanya mengizinkan browser menghubungi server ini, CARTO, OSRM, dan NYC GeoSearch.

Pengaturannya ada di `infra/`.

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
3. Kunci dan kata sandi tidak pernah ditulis di repo.
