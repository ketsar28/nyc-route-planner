# 01 · Fitur

Aplikasi punya empat halaman. Tampilan awalnya terang atau gelap mengikuti pengaturan perangkat. Tombol **Mode gelap** atau **Mode terang** di kanan atas menggantinya, dan pilihannya diingat di semua halaman. Di tablet dan HP tombolnya berupa ikon matahari atau bulan.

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
nama,alamat,latitude,longitude,muatan,buka,tutup
Toko Times Square,,40.7580,-73.9855,3,,
Kantor Wall Street,,40.7060,-74.0088,1,09.00,12.00
Lobi Empire State,350 5th Ave New York,,,2,,17.00
```

| Kolom | Isi | Judul lain yang dikenali |
|---|---|---|
| `alamat` | Alamat di New York City. Dipakai bila koordinatnya kosong | `address` |
| `latitude`, `longitude` | Koordinat, dengan titik atau koma desimal | `lat`, `lintang`, `lon`, `lng`, `long`, `bujur` |
| `nama` | Boleh kosong | `name`, `pelanggan`, `customer`, `label` |
| `muatan` | Bilangan bulat, kosong berarti 1 | `load`, `jumlah`, `berat` |
| `buka`, `tutup` | Jam paling awal dan paling akhir kendaraan mulai melayani, misalnya `13.30` atau `13:30` | `opens`, `mulai`, `closes`, `sampai` |

- Yang wajib hanya alamat, atau latitude dan longitude. Kolom lain boleh tidak ada.
- Berkasnya boleh Excel (`.xlsx`, lembar pertama) atau CSV.
- Satu titik juga bisa ditambahkan lewat kotak **Tambah titik dari alamat**.
- Titik tanpa nama diberi nama Titik 1, Titik 2, dan seterusnya.
- Pemisah CSV boleh koma, titik koma, atau tab.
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
| Kapasitas muatan | Satu angka untuk semua kendaraan, atau satu per kendaraan, misalnya `100, 80, 60` | Tanpa batas |
| Pencarian | Cepat (2 detik) atau Teliti (8 detik) | Cepat |

Lima pengaturan terakhir ada di dalam **Aturan lain**.

**Perkiraan biaya** berisi upah sopir per jam dan biaya kendaraan per km dalam dolar. Mengubahnya langsung mengubah angka biaya tanpa menyusun ulang rute. Jarak jalannya diperkirakan 1,5 kali garis lurus.

### 3. Baca hasilnya

- **Empat angka utama**: waktu selesai, waktu di jalan, kendaraan terpakai, dan titik terlayani. Persentasenya dibandingkan dengan [cara manual](04-penyusunan-rute.md#pembanding-cara-manual).
- **Peta**: rute digambar satu per satu, lalu perjalanannya diputar otomatis. Tekan Jeda untuk berhenti, atau klik titik untuk melihat jam tibanya.
- **Linimasa** di bawah peta: batang berarti di jalan, celah berarti bongkar atau menunggu. Geser untuk melompat ke jam lain.
- **Ikuti kendaraan**: klik nama kendaraan di linimasa. Kamera turun ke jalan dan mengikutinya di antara gedung. Klik sekali lagi untuk kembali.
- **Jadwal per kendaraan**: urutan titik, jam tiba, lama di jalan, dan lama menunggu bila titiknya belum buka.
- **Lembar sopir**: PDF dengan satu halaman per kendaraan, berisi jadwal, kode QR ke Google Maps, dan kolom tanda terima.
- **Excel dan CSV**: seluruh jadwal beserta koordinatnya. Excel memakai satu lembar per kendaraan.
- **Buka di Google Maps**: rute panjang dipecah menjadi beberapa tautan karena Google Maps membatasi jumlah titik.

Titik yang tidak muat dalam aturan disebutkan nama dan alasannya, dan titik lainnya tetap dijadwalkan.

Bila pengaturan berubah, hasil lama tetap tampil dengan pemberitahuan sampai **Susun rute** ditekan lagi.

### Privasi titik Anda

Daftar titik tidak disimpan ke berkas atau database. Hasil hitungnya hanya berada di memori server sampai aplikasi dimulai ulang atau tergeser hasil lain.

Pilihan **Gambar mengikuti jalan** mengirim koordinat ke layanan publik OSRM untuk mengambil bentuk jalan. Untuk titik milik sendiri, pilihan ini mati sejak awal. Tautan Google Maps juga membawa koordinat, tetapi hanya saat dibuka.

Alamat yang dicari, baik lewat kotak pencarian maupun kolom `alamat`, dikirim ke NYC GeoSearch milik kota New York.

## Durasi perjalanan

![Halaman Durasi perjalanan](gambar/durasi.webp)

1. Pilih tempat jemput dan tujuan dari daftar, cari alamatnya, klik peta, atau geser penandanya.
2. Pilih hari dan jam berangkat.
3. Lihat perkiraan durasi beserta rentang yang memuat 8 dari 10 perjalanan sejauh itu.

Grafik kiri menunjukkan durasi bila berangkat pada jam lain. Klik batangnya untuk memilih jam itu. Grafik kanan menunjukkan faktor yang membuat perjalanan lebih lama atau lebih cepat daripada perjalanan taksi rata-rata.

## Cara kerja

Menjelaskan asal data, akurasi, dan hal yang belum diperhitungkan. Di bagian atas ada rekaman pencarian rute yang sebenarnya, dari susunan awal sampai yang terbaik. Rekamannya bisa diputar atau digeser per langkah.

## Animasi

Setiap bagian halaman muncul dengan gerakannya sendiri saat pertama kali terlihat: judul terangkat, baris jadwal dan daftar masuk dari kiri, angka akurasi dihitung naik, dan grafik batang tumbuh. Gerakannya hanya sekali, jadi tidak mengganggu saat pengaturan diubah.

Di HP gerakannya sama, dengan sentuhan sebagai pengganti mouse:

- geser kota di Beranda ke samping untuk memutarnya, atau miringkan HP Android,
- kedua peta adu cepat berdampingan dan mulai saat terlihat,
- rute menggambar dirinya dan angka hasil bergulir saat Anda sampai di sana, bukan saat halaman dibuka,
- geser jari di grafik jam untuk melihat menit tiap jam, lalu angkat jari untuk memilihnya.

Tombol tema bekerja di semua halaman. Terang naik dari bawah seperti fajar, gelap turun dari atas seperti senja. Kota 3D dan adu cepat di Beranda ikut berganti antara siang dan malam.

Bila pengaturan "kurangi gerakan" di perangkat menyala, semua animasi berhenti dan isinya langsung tampil lengkap. Peta tetap bisa diputar dengan menekan tombolnya.

## Kaki halaman

Setiap halaman ditutup dengan nama pemilik, tahun hak cipta, dan tautan ke kode sumber. Tahunnya berganti sendiri setiap 1 Januari waktu Indonesia Barat.

## Membagikan pengaturan

Sebagian besar pengaturan tersimpan di alamat halaman. Nilai yang tidak masuk akal di alamat itu diabaikan. Salin alamatnya untuk membuka pengaturan yang sama di perangkat lain. Daftar titik milik sendiri tidak ikut di alamat.
