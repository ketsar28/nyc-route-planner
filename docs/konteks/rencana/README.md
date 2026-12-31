# Rencana fitur

Daftar yang masih kurang, diurutkan dari yang paling berguna. Yang sudah selesai dicatat di [status](../status.md). Setiap berkas bisa langsung dijadikan bahan pekerjaan, lihat [contoh permintaan](../contoh-permintaan.md).

Ukuran: **S** satu bagian kode, **M** beberapa bagian, **L** perlu layanan baru atau perubahan besar.

## Menguatkan yang sudah ada

| Rencana | Kenapa perlu | Ukuran | Syarat |
|---|---|---|---|
| [Tes performa](tes-performa.md) | Belum diketahui berapa pengguna yang sanggup dilayani | M | Persetujuan pemilik |
| [Pengamanan API](pengamanan-api.md) | API belum boleh dibuka untuk umum | M | Hanya bila API akan dibuka |

## Fitur baru

| Rencana | Manfaat | Ukuran |
|---|---|---|
| [Ubah rute manual](ubah-rute-manual.md) | Pengatur armada sering tahu hal yang tidak diketahui aplikasi | L |
| [Beberapa depot](beberapa-depot.md) | Perusahaan bisa punya lebih dari satu gudang | L |
| [Simpan rencana](simpan-rencana.md) | Rencana dengan titik sendiri bisa dibuka lagi | L |
| [Dua bahasa](dua-bahasa.md) | Kotanya New York, sebagian pengguna berbahasa Inggris | M |

Urutan yang disarankan: Dua bahasa, lalu Ubah rute manual. Simpan rencana dan beberapa depot membutuhkan perubahan yang lebih besar.

## Pekerjaan kecil

| Pekerjaan | Catatan |
|---|---|
| Pilih lisensi kode | Repo belum punya berkas `LICENSE`. Tanpa itu, orang lain secara hukum tidak boleh memakai ulang kodenya. Pilihannya milik pemilik |
| Kunci versi paket | `requirements.txt` memakai rentang versi, jadi pemasangan ulang bisa mendapat versi berbeda |
| Pembaruan paket otomatis | Aktifkan Dependabot untuk pip dan GitHub Actions |
| Pantau aplikasi | Streamlit Cloud menidurkan aplikasi yang lama tidak dibuka. Pemeriksaan terjadwal bisa memberi tahu bila aplikasi bermasalah |
| Bereskan Hugging Face | Salinan di sana gagal berjalan. Perbaiki atau hapus, lihat [status](../status.md) |

## Susunan berkas rencana

Tujuan, yang dilihat pengguna, cara mengerjakan, batasan, dan syarat selesai. Setelah selesai, hapus berkasnya dan pindahkan ringkasannya ke [status.md](../status.md).
