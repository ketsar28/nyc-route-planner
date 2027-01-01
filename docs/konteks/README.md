# Konteks proyek NYC Route Planner

Mulai dari sini bila baru pertama kali membuka proyek ini, atau akan melanjutkannya.

**Kalimat pembuka untuk percakapan baru:**

> Baca `docs/konteks/README.md`, `aturan.md`, dan `status.md`, lalu berkas lain yang disarankan tabel di README itu untuk pekerjaan ini. Ikuti aturannya. Setelah itu kerjakan: ...

Kalimat siap salin lainnya ada di [contoh-permintaan.md](contoh-permintaan.md).

## Proyek ini dalam satu paragraf

Aplikasi web yang menyusun rute pengantaran untuk armada di New York City dan memperkirakan lama perjalanan antara dua tempat. Waktu tempuh berasal dari model XGBoost yang belajar dari catatan taksi 2016, dan rutenya disusun dengan Google OR-Tools. Tampilannya memakai Streamlit, tersedia juga REST API dengan FastAPI. Tidak ada database, login, maupun kunci rahasia. Alamatnya https://rute.ketsarali.my.id, dirilis dengan tanda versi. Push ke `main` hanya memperbarui cadangannya di Streamlit Cloud.

## Isi folder ini

| Berkas | Isi |
|---|---|
| [aturan.md](aturan.md) | Hal yang harus dijaga |
| [status.md](status.md) | Keadaan sekarang dan yang menunggu pemilik |
| [kode.md](kode.md) | Letak kode, bentuk data, dan jebakan |
| [pengetahuan.md](pengetahuan.md) | Istilah, data, angka, dan layanan luar |
| [keahlian.md](keahlian.md) | Keahlian per jenis pekerjaan dan rujukan resminya |
| [resep.md](resep.md) | Langkah untuk pekerjaan yang berulang |
| [tampilan.md](tampilan.md) | Warna, susunan, dan gaya bahasa |
| [rencana/](rencana/README.md) | Yang masih kurang, satu berkas per fitur |
| [contoh-permintaan.md](contoh-permintaan.md) | Kalimat siap salin untuk memulai pekerjaan |

## Yang dibaca menurut pekerjaan

`aturan.md` dan `status.md` selalu dibaca. Tambahannya:

| Pekerjaan | Baca juga |
|---|---|
| Fitur baru | Berkasnya di `rencana/`, `kode.md`, `resep.md` |
| Aturan rute | `pengetahuan.md`, [04 · Penyusunan rute](../04-penyusunan-rute.md) |
| Model atau data | `pengetahuan.md`, [03 · Model durasi](../03-model-durasi.md) |
| Tampilan | `tampilan.md`, `kode.md` |
| Paket atau layanan baru | [08 · Teknologi](../08-teknologi.md) |
| API | [05 · REST API](../05-api.md), `resep.md` |
| Bug | `kode.md`, bagian jebakan |
| Rilis atau gangguan | [07 · Panduan operasional](../07-panduan-operasional.md) |

## Menjaga folder ini tetap benar

- Perbarui `status.md` setiap selesai satu pekerjaan.
- Keputusan baru dari pemilik ditulis di `aturan.md`, jebakan baru di `kode.md`.
- Bila isi folder ini berbeda dengan kode, kode yang benar. Perbaiki dokumennya.
- Jangan menulis kata sandi, token, atau data pribadi. Folder ini terbuka untuk umum.
