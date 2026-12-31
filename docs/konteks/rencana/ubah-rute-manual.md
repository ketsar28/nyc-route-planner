# Ubah rute manual

## Tujuan

Pengatur armada bisa memindahkan titik ke kendaraan lain atau menukar urutan, lalu langsung melihat akibatnya.

## Yang dilihat pengguna

- Di tabel jadwal: pindahkan titik ke kendaraan lain atau ubah urutannya.
- Waktu selesai diperbarui, disertai selisihnya dari rencana awal.
- Titik bisa dikunci ke satu kendaraan, lalu sisanya disusun ulang.
- Tombol untuk kembali ke rencana awal.

## Cara mengerjakan

1. Perubahan urutan cukup dihitung ulang dengan `build_route`. Tidak perlu mencari lagi.
2. Untuk titik terkunci, batasi pilihan kendaraannya: `routing.VehicleVar(index).SetValues([-1, vehicle])`. Nilai -1 berarti titik tetap boleh dilewati. Cara ini sudah dicoba. `SetAllowedVehiclesForIndex` menolak daftar Python di versi OR-Tools yang terpasang.
3. Mulai pencarian dari rencana yang sedang tampil lewat parameter `start` di `optimize`.
4. Tahap pertama cukup lewat tabel. Menggeser titik di peta menyusul.

## Batasan

Perubahan yang melanggar jam kerja tetap diizinkan, tetapi diberi peringatan. Keputusan akhir ada pada pengguna.

## Syarat selesai

- [ ] Peta, linimasa, jadwal, dan CSV mengikuti perubahan.
- [ ] Tidak ada titik yang hilang atau ganda setelah dipindah.
