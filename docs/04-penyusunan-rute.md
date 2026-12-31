# 04 · Penyusunan rute

## Masalahnya

Diketahui satu depot, sejumlah titik, dan beberapa kendaraan. Tentukan titik mana untuk kendaraan mana, dan dengan urutan apa. Setiap kendaraan berangkat dari depot dan kembali ke depot.

Jumlah kemungkinan susunannya terlalu besar untuk dicoba satu per satu. Google OR-Tools membuat susunan awal, lalu terus memperbaikinya sampai batas waktu pencarian habis. Hasilnya baik, tetapi tidak dijamin yang terbaik secara matematis.

## Dua tujuan

| Pilihan di layar | Nilai di API | Artinya |
|---|---|---|
| Semua cepat selesai | `seimbang` | Kendaraan terakhir kembali secepat mungkin. Cocok bila armada dan sopirnya sudah siap. |
| Total perjalanan tersingkat | `hemat` | Waktu di jalan sesedikit mungkin. Cocok bila bahan bakar lebih penting. Sebagian kendaraan bisa menganggur. |

Untuk `seimbang`, pencarian dimulai dari rencana manual lalu memperbaikinya. Tanpa titik awal itu, pencarian dengan banyak kendaraan mudah terjebak pada susunan yang hanya memakai sebagian armada.

## Aturan yang dipatuhi

- **Batas jam kerja** mencakup perjalanan, bongkar, dan kembali ke depot.
- **Batas titik per kendaraan** bila diisi.
- **Titik yang tidak muat dilewati**, bukan menggagalkan seluruh rencana. Titik hanya dilewati bila tidak ada jalan lain.

## Pembanding cara manual

Persentase penghematan harus punya pembanding yang jelas. Di sini pembandingnya meniru cara tanpa alat bantu:

1. Titik diurutkan menurut arahnya dari depot.
2. Titik dibagi rata ke semua kendaraan, sehingga tiap kendaraan mendapat satu wilayah.
3. Tiap kendaraan selalu menuju titik terdekat berikutnya.

Cara manual tidak memeriksa batas jam kerja. Bila ada titik yang dilewati, perbandingan tidak ditampilkan karena tidak adil.

Hasil pada beberapa percobaan dengan titik acak, tujuan `seimbang`:

| Titik | Kendaraan | Selesai lebih cepat daripada cara manual |
|---|---|---|
| 50 | 4 | 24 sampai 36% |
| 100 | 8 | 18 sampai 29% |

Angka ini berasal dari perkiraan model, bukan dari pengantaran sungguhan.

## Yang belum didukung

- Jendela waktu, misalnya harus tiba antara pukul 13.00 dan 14.00.
- Berat atau volume barang.
- Lebih dari satu depot.
- Waktu tempuh yang berubah selama rute berjalan. Semua memakai jam berangkat dari depot.

Cara menambahkannya ada di [rencana fitur](konteks/rencana/README.md).
