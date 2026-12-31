# Dua bahasa

## Tujuan

Aplikasi tersedia dalam bahasa Indonesia dan Inggris.

## Cara mengerjakan

1. Kumpulkan semua teks layar ke `ui/teks.py`, satu kamus per bahasa dengan kunci yang sama.
2. Pilihan bahasa tersimpan di alamat halaman. Pilihan awal mengikuti `st.context.locale`.
3. Pesan `PlannerError` dibuat di `planner/`, jadi beri kode kesalahan dan nilainya, lalu terjemahkan di halaman. Jangan menerjemahkan dengan mencocokkan kalimat.
4. Sesuaikan juga teks di `peta.js` dan `unggah.js`, format jam, tanda desimal, dan kepala kolom CSV hasil.
5. Nama hari dan nama pengaturan ikut tersimpan di alamat halaman. Tautan lama harus tetap terbuka dengan benar.

## Batasan

Jawaban API tetap satu bahasa supaya tidak merusak pemakainya.

## Syarat selesai

- [ ] Tes memastikan kedua kamus punya kunci yang sama.
- [ ] Tidak ada teks yang tertinggal saat bahasa diganti.
- [ ] Tampilan tetap rapi di lebar 320 piksel dalam kedua bahasa.
