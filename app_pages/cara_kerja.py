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

accuracy = predictor().accuracy


def number(value: float, digits: int = 0) -> str:
    """Angka dengan gaya Indonesia: titik untuk ribuan, koma untuk desimal."""
    return f"{value:,.{digits}f}".translate(str.maketrans(",.", ".,"))


with left:
    st.header("Memperkirakan durasi", anchor=False)
    st.markdown(
        f"""
Model XGBoost mempelajari {number(accuracy["train_trips"])} perjalanan taksi kuning New York dari
paruh pertama 2016. Untuk setiap perjalanan, model melihat letak jemput dan tujuan, jarak lurus,
jarak menurut blok jalan Manhattan, arah, hari, dan jam berangkat.

Perjalanan yang mustahil dibuang sebelum pelatihan, misalnya argo yang lupa dimatikan atau mobil
yang tercatat melaju lebih dari 110 km per jam. Tiga hari badai salju Januari 2016 juga dibuang.
"""
    )
    st.header("Menyusun rute", anchor=False)
    st.markdown(
        """
Waktu tempuh antara semua pasang titik dihitung lebih dulu untuk setiap jam kerja. Untuk 100 titik,
satu depot, dan 8 jam, jumlahnya 81.608 perkiraan. Google OR-Tools membuat susunan yang mematuhi
semua aturan. Setelah itu titik yang berdekatan dilepas dan disisipkan lagi berulang kali, selama
hasilnya terus membaik.

Jadwal akhirnya memakai lalu lintas pada jam ruas itu dilalui. Bila macet membuat janji jam atau
batas jam kerja terlewat, rutenya disusun ulang dengan waktu tempuh terlama.

Persentase penghematan dihitung terhadap **cara manual**: titik dibagi rata per wilayah menurut
arahnya dari depot, lalu setiap kendaraan selalu menuju titik terdekat berikutnya.
"""
    )

with right:
    st.subheader("Faktor yang paling berperan", anchor=False)
    st.caption("Porsi tiap faktor dalam mengurangi galat di seluruh model.")
    importance_chart(
        predictor().importance(),
        "Jarak berperan paling besar, disusul arah dan jalur, lalu jam berangkat",
        key="importance",
    )

st.header("Seberapa akurat", anchor=False)
st.html(
    f"""<dl class="akurasi">
    <div><dt>Rata-rata meleset</dt><dd>{number(accuracy["mae_minutes"], 1)} menit</dd></div>
    <div><dt>RMSLE</dt><dd>{number(accuracy["rmsle"], 2)}</dd></div>
    <div><dt>R² pada durasi</dt><dd>{number(accuracy["r2"], 2)}</dd></div>
    </dl>"""
)
st.markdown(
    f"""
Diukur langsung pada {number(accuracy["test_trips"])} perjalanan yang tidak dipakai melatih.
Rentang di halaman Durasi perjalanan memuat {number(100 * accuracy["inside_range"])}% di antaranya.
Perjalanan pendek lebih sulit ditebak, jadi rentangnya lebih lebar.

Waktu pada jadwal rute dibuat {number(100 * (accuracy["mean_ratio"] - 1))}% lebih lama daripada
perkiraan satu perjalanan. Sesekali jalan macet parah, dan tanpa koreksi itu total satu hari akan
selalu terlihat terlalu cepat.
"""
)

st.header("Yang belum diperhitungkan", anchor=False)
st.markdown(
    """
- **Kondisi hari ini.** Macet mendadak, penutupan jalan, dan cuaca tidak dibaca. Pola lalu
  lintasnya adalah pola tahun 2016.
- **Jenis kendaraan.** Durasi berasal dari taksi, jadi truk atau sepeda motor bisa berbeda.
- **Beberapa gudang.** Semua kendaraan berangkat dan kembali ke satu depot.
"""
)

st.header("Memakai lewat API", anchor=False)
st.markdown(
    f"""
Perhitungan yang sama tersedia sebagai REST API yang bisa dijalankan sendiri. Caranya ada di
[dokumentasi API]({REPO}/blob/main/docs/05-api.md).
"""
)
st.html(
    """<pre class="kode">curl -X POST http://localhost:8000/v1/duration \\
  -H "Content-Type: application/json" \\
  -d '{"start": {"latitude": 40.758, "longitude": -73.9855},
       "end": {"latitude": 40.6413, "longitude": -73.7781},
       "hour": 17, "day": 0}'</pre>"""
)
