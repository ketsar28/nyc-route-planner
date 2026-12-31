# Perkiraan biaya

## Tujuan

Menunjukkan penghematan dalam uang, supaya mudah dipakai untuk mengambil keputusan.

## Yang dilihat pengguna

Di **Aturan lain**, isian yang boleh kosong: upah sopir per jam dan biaya kendaraan per kilometer. Bila diisi, hasil menampilkan perkiraan biaya serta selisihnya dari cara manual.

## Cara mengerjakan

1. Biaya sopir = jumlah `duration` semua kendaraan × upah per jam.
2. Biaya jarak = jarak × biaya per kilometer. `route_distance_km` di `planner/export.py` menghitung garis lurus, jadi hasilnya terlalu kecil.
3. Jarak jalan bisa diambil dari jawaban OSRM, tetapi data itu hanya ada di browser. Pilihan yang lebih sederhana adalah garis lurus dikali faktor yang bisa diubah pengguna dan ditulis jelas di layar.
4. Mata uang awal dolar AS.

## Batasan

Jangan mengisi upah atau harga awal dengan angka karangan. Biarkan kosong sampai pengguna mengisinya.

## Syarat selesai

- [ ] Tanpa isian biaya, tampilan tidak berubah.
- [ ] Rumus dan faktor jaraknya dijelaskan di dekat hasil.
