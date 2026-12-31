# Rencana fitur

Daftar yang masih kurang, diurutkan dari yang paling berguna. Belum ada yang dikerjakan. Setiap berkas bisa langsung dijadikan bahan pekerjaan, lihat [contoh permintaan](../contoh-permintaan.md).

Ukuran: **S** satu bagian kode, **M** beberapa bagian, **L** perlu layanan baru atau perubahan besar.

## Menguatkan yang sudah ada

| Rencana | Kenapa perlu | Ukuran | Syarat |
|---|---|---|---|
| [Ukur akurasi model](ukur-akurasi-model.md) | Akurasi model yang dipakai aplikasi belum pernah diukur | M | `train.csv` dari Kaggle |
| [Tes performa](tes-performa.md) | Belum diketahui berapa pengguna yang sanggup dilayani | M | Persetujuan pemilik |
| [Pengamanan API](pengamanan-api.md) | API belum boleh dibuka untuk umum | M | Hanya bila API akan dibuka |

## Fitur baru

| Rencana | Manfaat | Ukuran |
|---|---|---|
| [Cari alamat](cari-alamat.md) | Pengguna tidak perlu tahu koordinat | M |
| [Berkas Excel](berkas-excel.md) | Daftar pelanggan biasanya disimpan di Excel | S |
| [Jendela waktu](jendela-waktu.md) | Pelanggan sering minta jam tertentu | M |
| [Batas muatan](batas-muatan.md) | Kendaraan punya kapasitas berbeda | M |
| [Lembar sopir](lembar-sopir.md) | Jadwal bisa dicetak atau dikirim ke sopir | S |
| [Ubah rute manual](ubah-rute-manual.md) | Pengatur armada sering tahu hal yang tidak diketahui aplikasi | L |
| [Lalu lintas per jam](lalu-lintas-per-jam.md) | Jam tiba lebih tepat untuk rute pagi buta dan malam | M |
| [Perkiraan biaya](perkiraan-biaya.md) | Penghematan terlihat dalam uang, bukan hanya menit | S |
| [Beberapa depot](beberapa-depot.md) | Perusahaan bisa punya lebih dari satu gudang | L |
| [Simpan rencana](simpan-rencana.md) | Rencana dengan titik sendiri bisa dibuka lagi | L |
| [Dua bahasa](dua-bahasa.md) | Kotanya New York, sebagian pengguna berbahasa Inggris | M |

Urutan yang disarankan: Cari alamat, Berkas Excel, Jendela waktu, lalu Lembar sopir. Keempatnya paling terasa bagi pengguna dan tidak membutuhkan server baru.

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
