# Lalu lintas per jam

## Tujuan

Waktu tempuh mengikuti jam saat ruas itu dilalui. Sekarang seluruh rute memakai jam berangkat dari depot.

## Seberapa penting

Rata-rata waktu tempuh antara 20 titik contoh pada hari Selasa, menurut model:

| Jam | 3 | 6 | 9 | 12 | 14 | 17 | 20 | 23 |
|---|---|---|---|---|---|---|---|---|
| Menit | 10,2 | 12,3 | 20,7 | 20,8 | 20,9 | 20,7 | 14,5 | 12,7 |

Untuk rute siang, hasilnya hampir tidak berubah. Manfaatnya terasa untuk rute yang mulai sebelum pukul 9 atau berakhir setelah pukul 17.

## Cara mengerjakan

OR-Tools tidak menyediakan waktu tempuh yang berubah menurut jam secara langsung. Mulai dari cara yang sederhana:

1. Hitung matriks untuk setiap jam kerja dengan `DurationPredictor.matrix`.
2. Susun rute dengan matriks jam berangkat, seperti sekarang.
3. Hitung ulang jadwalnya di `build_route`, dengan matriks sesuai jam kendaraan meninggalkan titik.
4. Bila jadwalnya berubah banyak, susun ulang dengan matriks rata-rata dari jam yang dilalui, lalu bandingkan.

## Batasan

- Jadwal baru bisa melewati batas jam kerja. Periksa lagi dan beri tahu pengguna.
- Cara manual harus dihitung dengan cara yang sama.
- Rute yang melewati tengah malam memakai hari berikutnya.

## Syarat selesai

- [ ] Rute yang seluruhnya berada di jam yang sama menghasilkan jadwal yang sama seperti sebelumnya.
- [ ] Batasan "Perubahan jam di tengah rute" dihapus dari halaman Cara kerja dan dokumentasi.
