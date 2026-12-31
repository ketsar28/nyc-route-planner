# 04 · Penyusunan rute

## Masalahnya

Diketahui satu depot, sejumlah titik, dan beberapa kendaraan. Tentukan titik mana untuk kendaraan mana, dan dengan urutan apa. Setiap kendaraan berangkat dari depot dan kembali ke depot.

Jumlah kemungkinan susunannya terlalu besar untuk dicoba satu per satu. Pencariannya dua tahap, sampai batas waktu habis:

1. **Google OR-Tools** membuat susunan yang mematuhi semua aturan. Bagiannya 30% dari waktu pencarian.
2. **Merapikan** (`planner/polish.py`): sekelompok titik yang berdekatan dilepas, lalu disisipkan satu per satu di tempat termurah. Ini diulang ratusan sampai ribuan kali. Susunan yang sedikit lebih buruk kadang diterima di awal, supaya pencarian tidak berhenti terlalu dini.

Tahap kedua penting untuk tujuan "semua cepat selesai". OR-Tools hanya melihat kendaraan yang paling lama, sehingga sulit menemukan perbaikan kecil di kendaraan lain. Pada 100 titik dan 8 kendaraan, armada selesai 14 sampai 25% lebih cepat daripada dengan OR-Tools saja dalam waktu yang sama.

Bila ada titik dengan jam buka atau tutup, seluruh waktu diberikan ke OR-Tools, karena urutannya jauh lebih terikat.

Hasilnya baik, tetapi tidak dijamin yang terbaik secara matematis.

## Lalu lintas sepanjang hari

Waktu tempuh dihitung untuk setiap jam kerja, termasuk bila rutenya melewati tengah malam. Pencarian memakai rata-ratanya, lalu jadwal akhir dihitung ulang dengan waktu pada jam ruas itu dilalui.

Bila jam sibuk membuat aturan terlewat, rutenya disusun ulang dengan waktu tempuh terlama di setiap ruas. Dengan begitu janji jam dan batas jam kerja di jadwal selalu ditepati.

## Dua tujuan

| Pilihan di layar | Nilai di API | Artinya |
|---|---|---|
| Semua cepat selesai | `seimbang` | Kendaraan terakhir kembali secepat mungkin. Cocok bila armada dan sopirnya sudah siap. |
| Total perjalanan tersingkat | `hemat` | Waktu di jalan sesedikit mungkin. Cocok bila bahan bakar lebih penting. Sebagian kendaraan bisa menganggur. |

Untuk `seimbang`, pencarian dimulai dari rencana manual lalu memperbaikinya. Tanpa titik awal itu, pencarian dengan banyak kendaraan mudah terjebak pada susunan yang hanya memakai sebagian armada.

## Aturan yang dipatuhi

- **Batas jam kerja** mencakup perjalanan, bongkar, dan kembali ke depot.
- **Batas titik per kendaraan** bila diisi.
- **Kapasitas muatan** tiap kendaraan. Titik tanpa muatan dihitung 1.
- **Jam buka dan tutup** tiap titik. Kendaraan yang datang lebih awal menunggu. Jam tutup adalah batas mulai melayani, bukan batas selesai.
- **Titik yang tidak muat dilewati** beserta alasannya, bukan menggagalkan seluruh rencana. Titik hanya dilewati bila tidak ada jalan lain.

## Pembanding cara manual

Persentase penghematan harus punya pembanding yang jelas. Di sini pembandingnya meniru cara tanpa alat bantu:

1. Titik diurutkan menurut arahnya dari depot.
2. Titik dibagi rata ke semua kendaraan, sehingga tiap kendaraan mendapat satu wilayah.
3. Tiap kendaraan selalu menuju titik terdekat berikutnya.

Cara manual tidak memeriksa aturan apa pun. Perbandingan tidak ditampilkan bila ada titik yang dilewati, atau bila cara manual melanggar kapasitas maupun jam titik, karena tidak adil.

Hasil pada enam percobaan dengan titik, depot, hari, dan jam yang berbeda, tujuan `seimbang`:

| Titik | Kendaraan | Selesai lebih cepat daripada cara manual |
|---|---|---|
| 50 | 4 | 5 sampai 36%, di tengah 27% |
| 100 | 8 | 5 sampai 36%, di tengah 30% |

Angka ini berasal dari perkiraan model, bukan dari pengantaran sungguhan.

## Yang belum didukung

- Lebih dari satu depot.
- Dua ukuran muatan sekaligus, misalnya berat dan volume.
- Jam istirahat sopir.

Cara menambahkannya ada di [rencana fitur](konteks/rencana/README.md).
