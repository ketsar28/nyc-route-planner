import streamlit as st

from ui.data import predictor
from ui.grafik import importance_chart
from ui.komponen import component
from ui.tata_letak import REPO, page_header

page_header(
    "Cara kerja",
    "Dari mana angkanya berasal, seberapa bisa dipercaya, dan apa yang belum diperhitungkan.",
)

_SEARCH = component("pencarian")

st.header("Lihat rutenya dirapikan", anchor=False)
st.markdown(
    "Ini rekaman pencarian yang sebenarnya, untuk 50 titik dan 4 kendaraan. Setiap langkah adalah "
    "susunan baru yang selesai lebih cepat. Geser untuk melihat satu per satu."
)
_SEARCH(key="search")

st.space("medium")
with st.container(key="tata_cara"):
    left, right = st.columns([3, 2], gap="large")

with left:
    st.header("Memperkirakan durasi", anchor=False)
    st.markdown(
        """
Model XGBoost mempelajari 198.520 perjalanan taksi kuning New York dari paruh pertama 2016.
Untuk setiap perjalanan, model melihat jarak, arah, hari, jam berangkat, serta zona jemput dan
tujuan. Kota dibagi menjadi 15 zona berdasarkan kepadatan titik jemput.

Perjalanan di bawah satu menit atau di atas enam jam dibuang sebelum pelatihan, karena hampir
selalu berasal dari argo yang salah dinyalakan.
"""
    )
    st.header("Menyusun rute", anchor=False)
    st.markdown(
        """
Waktu tempuh antara semua pasang titik dihitung lebih dulu. Untuk 100 titik dan satu depot,
jumlahnya 10.201 pasang. Google OR-Tools lalu mencari pembagian dan urutan kunjungan terbaik
dalam batas waktu pencarian, dengan mematuhi jam kerja dan batas titik per kendaraan.

Persentase penghematan dihitung terhadap **cara manual**: titik dibagi rata per wilayah menurut
arahnya dari depot, lalu setiap kendaraan selalu menuju titik terdekat berikutnya.
"""
    )

with right:
    st.subheader("Faktor yang paling berperan", anchor=False)
    st.caption("Porsi tiap faktor dalam mengurangi galat di seluruh model.")
    importance_chart(
        predictor().importance(),
        "Jarak berperan paling besar, disusul lokasi jemput dan lokasi tujuan",
        key="importance",
    )

st.header("Seberapa akurat", anchor=False)
st.html(
    """<dl class="akurasi">
    <div><dt>Galat rata-rata</dt><dd>2,9 menit</dd></div>
    <div><dt>RMSLE</dt><dd>0,31</dd></div>
    <div><dt>R² pada durasi</dt><dd>0,79</dd></div>
    </dl>"""
)
st.markdown(
    f"""
Angka ini berasal dari percobaan di [notebook riset]({REPO}/blob/main/riset/nyc_analysis.ipynb),
diuji pada 20% data yang tidak dipakai melatih. Percobaan itu memakai seluruh 1,45 juta perjalanan
dan pengaturan yang sedikit berbeda dari model di aplikasi ini, jadi anggap sebagai gambaran,
bukan jaminan. Rentang durasi di halaman Durasi perjalanan dihitung dari RMSLE tersebut.
"""
)

st.header("Yang belum diperhitungkan", anchor=False)
st.markdown(
    """
- **Kondisi hari ini.** Macet mendadak, penutupan jalan, dan cuaca tidak dibaca. Pola lalu
  lintasnya adalah pola tahun 2016.
- **Perubahan jam di tengah rute.** Semua waktu tempuh memakai jam berangkat dari depot.
- **Janji jam antar.** Titik belum bisa diberi jendela waktu, misalnya harus tiba pukul 14.00.
- **Jenis kendaraan.** Durasi berasal dari taksi, jadi truk atau sepeda motor bisa berbeda.
"""
)

st.header("Memakai lewat API", anchor=False)
st.markdown(
    f"""
Perhitungan yang sama tersedia sebagai REST API yang bisa dijalankan sendiri. Caranya ada di
[dokumentasi API]({REPO}/blob/main/docs/05-api.md).
"""
)
st.code(
    """curl -X POST http://localhost:8000/v1/duration \\
  -H "Content-Type: application/json" \\
  -d '{"start": {"latitude": 40.758, "longitude": -73.9855},
       "end": {"latitude": 40.6413, "longitude": -73.7781},
       "hour": 17, "day": 0}'""",
    language="bash",
    wrap_lines=True,
)
