# Peta kode

Gambaran besar dan alasan di balik susunannya ada di [02 · Arsitektur](../02-arsitektur.md). Berkas ini menjawab "mau mengubah sesuatu, buka berkas mana?" dan mencatat jebakan yang pernah terjadi.

## Letak yang sering diubah

| Ingin mengubah | Buka |
|---|---|
| Menu dan nama halaman | `nyc_app.py`. Halaman baru ditambahkan juga ke `PAGES` di `ui/komponen/bilah.js` dan ke daftar alamat di `infra/nginx.contoh.conf` |
| Kaki halaman dan tahunnya | `footer` di `ui/tata_letak.py` |
| Tombol tema | `ui/bilah.py` dan `ui/komponen/bilah.*` |
| Gerakan masuk tiap bagian | `RULES` di `ui/komponen/gerak.js` |
| Tabel jadwal | `ui/jadwal.py`, gayanya `.jadwal` di `ui/gaya.css` |
| Isi satu halaman | `app_pages/beranda.py`, `rute.py`, `durasi.py`, `cara_kerja.py` |
| Warna dan huruf | `.streamlit/config.toml`, lalu `ui/gaya.css` |
| Warna kendaraan | `VEHICLE_COLORS` di `ui/peta.py`, dan `VEHICLES` di `ui/komponen/dasar.js` untuk Beranda dan Cara kerja |
| Kota 3D, cerita, adu cepat | `ui/komponen/beranda.js`. Sudut kamera tiap bab ada di `SHOTS` |
| Halaman pengenalan untuk mesin pencari | `situs/teks.json`, `situs/templat.html`, `situs/gaya.css` |
| Tulisan di Beranda | `ui/komponen/beranda.html` |
| Kepala halaman dan menu | `.kepala` di `ui/gaya.css`, gambarnya `static/jalur.svg` |
| Peta, penanda, pemutar, linimasa | `ui/komponen/peta.js` dan `peta.css`, data dikirim dari `ui/peta.py` |
| Kotak unggah | `ui/komponen/unggah.js`, `ui/unggah.py` |
| Angka bergulir dan grafik | `ui/grafik.py`, `ui/komponen/angka.*`, `ui/komponen/grafik.*` |
| Nama tempat dan zona | `planner/places.py` |
| Kolom CSV dan Excel yang diterima | `COLUMNS` dan `ADDRESS_COLUMNS` di `planner/stops.py` |
| Kotak pencarian alamat | `ui/komponen/alamat.js`, `ui/alamat.py` |
| Layanan alamat di server | `planner/addresses.py` |
| Jatah per pengunjung dan pemeriksaan kiriman browser | `ui/penjaga.py` |
| Batas jumlah titik | `MIN_STOPS`, `MAX_STOPS` di `planner/stops.py` |
| Batas wilayah | `LAT_MIN` sampai `LON_MAX` di `planner/geo.py` |
| Aturan rute | `Settings`, `Orders`, dan `optimize` di `planner/optimizer.py` |
| Pencarian lanjutan | `planner/polish.py` |
| Alasan titik dilewati | `_skip_reason` di `planner/service.py` |
| Fitur yang dibaca model | `trip_features` di `planner/predictor.py` |
| Isi jadwal, CSV, dan Excel | `planner/export.py` |
| Lembar sopir | `planner/driver_sheet.py` |
| Endpoint API | `api/main.py`, bentuk datanya di `api/schemas.py` |

## Bentuk data yang dipakai di mana-mana

| Data | Bentuk |
|---|---|
| Daftar titik | DataFrame dengan kolom `name`, `latitude`, `longitude`, dan bila ada `load`, `opens`, `closes`. Jam disimpan sebagai teks seperti `13.30` |
| `points` | Array `[lat, lon]`. Baris 0 adalah depot, baris n+1 adalah titik ke-n |
| `matrix` | Waktu tempuh dalam detik, bilangan bulat. `matrix[i, j]` adalah dari i ke j, dan tidak simetris. Bentuk tiga dimensi berisi satu matriks untuk setiap jam sejak berangkat |
| `Settings` | Semua aturan satu rencana. Waktu dalam detik |
| `Orders` | Muatan dan jam tiap titik. Jam dalam detik sejak berangkat dari depot |
| `Plan` | `routes` dan `skipped`. `skipped` berisi nomor node, bukan nomor titik |
| `Visit` | `arrival` dan `departure` dihitung dalam detik sejak berangkat dari depot. `departure` sudah termasuk waktu menunggu |

Yang paling sering keliru: **node = nomor titik + 1**, karena node 0 adalah depot. API mengembalikan nomor titik mulai dari 0.

## Pola yang dipakai

- Nama fungsi dan variabel dalam bahasa Inggris. Komentar, docstring, dan nama tes dalam bahasa Indonesia.
- Kesalahan masukan memakai `PlannerError` dengan kalimat yang siap ditampilkan. Halaman menampilkannya dengan `st.error`, API menjawab 422.
- Hasil di Rute armada baru dihitung setelah tombol ditekan. Permintaan terakhir disimpan di `st.session_state.planned`.
- Pengaturan yang ingin ikut di alamat halaman diberi `bind="query-params"`.
- Model dimuat sekali lewat `st.cache_resource` di web dan `lru_cache` di API.

## Jebakan yang pernah terjadi

| Jebakan | Yang benar |
|---|---|
| Argumen fungsi `st.cache_data` diawali garis bawah | Streamlit mengabaikannya sebagai kunci, sehingga hasil lama tampil lagi. Jangan dipakai untuk data yang memengaruhi hasil |
| Mencari isi peta dengan `document.querySelector` | Tidak ketemu, karena komponen berada di shadow DOM. Pakai locator Playwright |
| SVG ditulis langsung di `st.html` | Dihapus oleh Streamlit. Simpan sebagai berkas di `static/` lalu pakai sebagai latar |
| Berkas `.js` di `static/` dipanggil lewat `<script src>` | Bisa dikirim sebagai teks biasa. `peta.js` memuatnya lewat blob |
| Tujuan `seimbang` dengan banyak kendaraan dicari dari nol | Terjebak pada susunan yang kalah dari cara manual. Mulai dari rencana manual |
| Jadwal per jam lebih lama daripada rata-rata yang dipakai mencari | Janji jam bisa terlewat. `plan_routes` memeriksanya dengan `follows_rules`, lalu menyusun ulang dengan waktu terlama |
| Excel menyimpan `13.30` sebagai angka 13,3 | Satu angka di belakang titik dibaca sebagai puluhan menit oleh `minutes_of` |
| Tes terasa macet | Pencarian rute dibatasi waktu, jadi komputer yang penuh membuat hasilnya lebih buruk, bukan lebih lama. Jalankan ulang saat komputer longgar |
| Nilai `NaN` di permintaan API | Tidak bisa ditulis sebagai JSON dan menjadi galat 500. Nilai masukan tidak dikirim balik |
| Animasi pada penanda peta memakai `transform` | MapLibre sudah memakainya untuk letak penanda. Pakai `scale` atau elemen di dalamnya |
| Latar gambar pada elemen dengan `border-image` | Tertutup oleh `border-image`. Taruh gambarnya di `::before` |
| `st.dataframe` dan `st.code` | Menambah unduhan 1,2 MB dan 1,5 MB di browser. Pakai `schedule_table` di `ui/jadwal.py` dan `<pre class="kode">` |
| Komponen berisi `display: flex` dengan `overflow: hidden` di layar sempit | Isinya menyusut dan terpotong. Beri `flex: none` pada isinya |
| Warna `var(--st-...)` tidak berlaku | Variabel itu hanya ada di dalam komponen. Di `ui/gaya.css` pakai `light-dark(terang, gelap)`, contohnya `--permukaan` |
| Tombol tema tidak bekerja setelah Streamlit diperbarui | Tombol ini memakai pengatur tema di pohon React milik Streamlit. Periksa `themeContext` di `ui/komponen/bilah.js`. Bila tidak ditemukan, halaman dimuat ulang dengan tema yang dipilih |
| Satu klik diproses dua kali | Streamlit memanggil fungsi utama komponen lagi saat data atau tema berubah, tanpa membersihkan yang lama. Akhiri fungsinya dengan `return renew(parentElement, pembersih)` dari `dasar.js` |
| Animasi ada di laptop tetapi tidak terlihat di HP | Gerakannya mulai saat halaman dimuat, padahal bagiannya masih di bawah layar. Mulai dengan `onFirstView`, atau `whenSeen` di `peta.js` |
| Tab berhenti saat tema diganti di Beranda | Jangan memakai View Transitions. Bersama adegan 3D, transisi itu lambat dan bisa mematikan tab |
| Menu tablet dilipat menjadi "2 more" | Streamlit menyisakan 200 piksel di kanan menu. Diatur di `ui/gaya.css` untuk lebar 768 sampai 860 |
| Koordinat tertukar | MapLibre dan OSRM memakai `[lon, lat]`, sedangkan `planner/` memakai `[lat, lon]` |
| Hari dimulai dari angka 1 | Di sini 0 = Senin dan 6 = Minggu, sama dengan pandas |
| Tes browser gagal saat komputer sibuk | Peta bisa butuh 7 sampai 9 detik. Jangan menurunkan `WAIT` |
| `?seed=1e999` membuat halaman galat | `st.number_input` dengan `bind="query-params"` tidak menyaring angka tak terhingga, dan menghapusnya dari `st.query_params` tidak menolong karena Streamlit menyimpan salinan alamat awal. Lepaskan `bind` bila nilainya tidak sah. `st.slider` tidak terkena |
| Satu `proxy_set_header` di dalam `location` Nginx | Membatalkan semua `proxy_set_header` milik `server`. Ulangi seluruhnya di `location` itu, terutama `X-Real-IP` |
| Halaman lambat terbuka di koneksi pelan | Streamlit tidak memadatkan berkasnya, dan Nginx bawaan hanya memadatkan HTML. Jenis berkas lain harus disebut di `gzip_types` |
| 404 untuk `/rute/_stcore/...` di console | Streamlit sedang mencari alamat dasarnya. Tidak berpengaruh |
