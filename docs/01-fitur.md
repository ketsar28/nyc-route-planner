# 01 · Fitur

Aplikasi punya empat halaman. Tampilan terang atau gelap mengikuti pengaturan perangkat.

## Beranda

![Beranda](gambar/beranda.webp)

- **Kota dari titik taksi.** Setiap cahaya adalah satu lokasi jemput taksi yang asli. Makin ramai tempatnya, makin tinggi menaranya.
- **Cerita saat digulir.** Satu contoh nyata diperlihatkan dari titik yang tersebar sampai kendaraannya berjalan.
- **Adu cepat.** Rute cara manual dan rute perencana berjalan bersamaan untuk 2, 4, atau 6 kendaraan.

Rute di Beranda sudah dihitung sebelumnya, jadi tidak membebani server.

## Rute armada

![Halaman Rute armada](gambar/rute.webp)

### 1. Pilih titik pengantaran

| Pilihan | Kegunaan |
|---|---|
| Contoh acak | Mencoba aplikasi dengan 10 sampai 100 titik jemput taksi. Nomor contoh yang sama selalu memberi titik yang sama. |
| Titik saya | Memakai daftar sendiri, 2 sampai 100 titik. |

Untuk **Titik saya**, ada tiga cara memasukkan daftar:

- klik kotak unggah lalu pilih berkas,
- seret berkas ke mana saja di halaman,
- salin tabel atau berkasnya, lalu tekan Ctrl+V.

Format yang diterima:

```csv
nama,latitude,longitude
Toko Times Square,40.7580,-73.9855
Kantor Wall Street,40.7060,-74.0088
```

- Judul kolom boleh `latitude`, `lat`, atau `lintang`, dan `longitude`, `lon`, `lng`, `long`, atau `bujur`.
- Kolom nama tidak wajib. Titik tanpa nama diberi nama Titik 1, Titik 2, dan seterusnya.
- Pemisahnya boleh koma, titik koma, atau tab.
- Pasangan koordinat dari Google Maps, misalnya `40.7580, -73.9855`, bisa langsung ditempel satu per baris.

Setelah masuk, daftar tampil sebagai tabel yang bisa diubah. Baris yang salah disebutkan nomornya.

### 2. Atur armada

| Pengaturan | Pilihan | Awal |
|---|---|---|
| Berangkat dari | 15 zona, atau titik pertama di daftar Anda | Penn Station |
| Jumlah kendaraan | 1 sampai 8 | 4 |
| Hari dan jam berangkat | Senin sampai Minggu, 00.00 sampai 23.00 | Selasa, 09.00 |
| Yang diutamakan | Semua cepat selesai, atau total perjalanan tersingkat | Semua cepat selesai |
| Waktu bongkar per titik | 0 sampai 120 menit | 5 menit |
| Batas jam kerja | 1 sampai 16 jam | 8 jam |
| Batas titik per kendaraan | Bebas atau 1 sampai 100 | Tanpa batas |
| Pencarian | Cepat (2 detik) atau Teliti (8 detik) | Cepat |

Empat pengaturan terakhir ada di dalam **Aturan lain**.

### 3. Baca hasilnya

- **Empat angka utama**: waktu selesai, waktu di jalan, kendaraan terpakai, dan titik terlayani. Persentasenya dibandingkan dengan [cara manual](04-penyusunan-rute.md#pembanding-cara-manual).
- **Peta**: rute digambar satu per satu, lalu perjalanannya diputar otomatis. Tekan Jeda untuk berhenti, atau klik titik untuk melihat jam tibanya.
- **Linimasa** di bawah peta: batang berarti di jalan, celah berarti bongkar. Geser untuk melompat ke jam lain.
- **Jadwal per kendaraan**: urutan titik, jam tiba, dan lama di jalan. Koordinatnya ada di berkas CSV.
- **Ikuti kendaraan**: klik nama kendaraan di linimasa. Kamera turun ke jalan dan mengikutinya di antara gedung. Klik sekali lagi untuk kembali.
- **Jadwal per kendaraan**: bisa diunduh sebagai CSV atau dibuka di Google Maps. Rute panjang dipecah menjadi beberapa tautan karena Google Maps membatasi jumlah titik.

Titik yang tidak muat dalam aturan disebutkan namanya, dan titik lainnya tetap dijadwalkan.

Bila pengaturan berubah, hasil lama tetap tampil dengan pemberitahuan sampai **Susun rute** ditekan lagi.

### Privasi titik Anda

Daftar titik tidak disimpan ke berkas atau database. Hasil hitungnya hanya berada di memori server sampai aplikasi dimulai ulang atau tergeser hasil lain.

Pilihan **Gambar mengikuti jalan** mengirim koordinat ke layanan publik OSRM untuk mengambil bentuk jalan. Untuk titik milik sendiri, pilihan ini mati sejak awal. Tautan Google Maps juga membawa koordinat, tetapi hanya saat dibuka.

## Durasi perjalanan

![Halaman Durasi perjalanan](gambar/durasi.webp)

1. Pilih tempat jemput dan tujuan dari daftar, klik peta, atau geser penandanya.
2. Pilih hari dan jam berangkat.
3. Lihat perkiraan durasi beserta rentang wajarnya.

Grafik kiri menunjukkan durasi bila berangkat pada jam lain. Klik batangnya untuk memilih jam itu. Grafik kanan menunjukkan faktor yang membuat perjalanan lebih lama atau lebih cepat daripada perjalanan taksi rata-rata.

## Cara kerja

Menjelaskan asal data, akurasi, dan hal yang belum diperhitungkan. Di bagian atas ada rekaman pencarian rute yang sebenarnya, dari susunan awal sampai yang terbaik. Rekamannya bisa diputar atau digeser per langkah.

## Animasi

Bila pengaturan "kurangi gerakan" di perangkat menyala, semua animasi berhenti dan isinya langsung tampil lengkap. Peta tetap bisa diputar dengan menekan tombolnya.

## Membagikan pengaturan

Sebagian besar pengaturan tersimpan di alamat halaman. Salin alamatnya untuk membuka pengaturan yang sama di perangkat lain. Daftar titik milik sendiri tidak ikut di alamat.
