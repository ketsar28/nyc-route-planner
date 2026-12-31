# Lembar sopir

## Tujuan

Setiap sopir menerima jadwalnya sendiri, di kertas atau di HP.

## Yang dilihat pengguna

Tombol **Unduh lembar sopir** di Jadwal per kendaraan. Isinya satu halaman per kendaraan: nama depot, jam berangkat, tabel titik dengan jam tiba, tempat paraf, dan kode QR ke Google Maps.

## Cara mengerjakan

1. Modul baru `planner/lembar.py` yang membuat PDF dari `itinerary` dan `maps_links`.
2. Pilih pustaka PDF murni Python, misalnya `fpdf2`, supaya tidak perlu paket sistem di Streamlit Cloud.
3. Sertakan huruf yang mendukung nama dengan aksara di luar Latin.
4. Rute panjang punya beberapa tautan Maps, jadi beri satu kode QR per bagian.

## Batasan

Tanpa gambar peta. Peta dasar punya syarat pemakaian untuk cetakan, dan tautan Maps sudah cukup.

## Syarat selesai

- [ ] Kendaraan dengan 100 titik tetap rapi di beberapa halaman.
- [ ] Nama yang panjang tidak menabrak kolom lain.
- [ ] Terbaca saat dicetak hitam putih.
