import streamlit as st

from planner.export import duration_text
from ui.data import cover

data = cover()
manual, optimized = data["manual_finish_seconds"], data["finish_seconds"]

with st.container(key="sampul"):
    st.html(
        """<div class="sampul-teks"><h1>Rute armada New York yang lebih cepat selesai</h1>
        <p>Masukkan titik pengantaran dan jumlah kendaraan. Lama tiap perjalanan diperkirakan
        dari catatan taksi kota, lalu urutan kunjungannya disusun untuk Anda.</p></div>"""
    )
    with st.container(horizontal=True):
        with st.container(key="sampul_utama", width="content"):
            st.page_link("app_pages/rute.py", label="Susun rute")
        st.page_link("app_pages/durasi.py", label="Cek durasi perjalanan")

st.caption(
    "Setiap titik kuning adalah satu lokasi jemput taksi pada 2016. "
    "Garis berwarna adalah rute empat kendaraan hasil perencana ini."
)

st.space("medium")
left, right = st.columns([2, 3], gap="large", vertical_alignment="center")
with left:
    st.header(f"Selesai {round(100 * (manual - optimized) / manual)}% lebih cepat", anchor=False)
    st.markdown(
        f"Contoh di atas: {data['stops']} titik, {data['vehicles']} kendaraan, berangkat dari "
        "Penn Station hari Selasa pukul 09.00. Pembandingnya adalah cara yang biasa dipakai tanpa "
        "alat bantu, yaitu membagi wilayah lalu selalu menuju titik terdekat."
    )
with right:
    st.html(
        f"""<div class="banding">
        <div class="banding-baris"><span>Cara manual</span>
        <div class="banding-batang banding-lama">{duration_text(manual)}</div></div>
        <div class="banding-baris"><span>Dengan perencana</span>
        <div class="banding-batang banding-baru" style="width:{100 * optimized / manual:.1f}%">
        {duration_text(optimized)}</div></div></div>"""
    )

st.space("medium")
st.header("Dari daftar titik menjadi jadwal", anchor=False)
steps = (
    (
        "Masukkan titik",
        "Pakai contoh acak, unggah CSV, atau tempel koordinat langsung dari Excel dan Google Maps.",
    ),
    (
        "Waktu tempuh dihitung",
        "Setiap pasang titik diperkirakan durasinya menurut hari dan jam berangkat.",
    ),
    (
        "Rute disusun",
        "Titik dibagi ke kendaraan dan diurutkan, sesuai waktu bongkar dan jam kerja.",
    ),
    (
        "Jadwal siap dipakai",
        "Lihat perjalanannya di peta, buka di Google Maps, atau unduh sebagai CSV.",
    ),
)
colors = ("#1b64be", "#c2470b", "#00756a", "#6a4ce2")
items = "".join(
    f'<li><span class="bulat" style="background:{color}">{number}</span>'
    f"<b>{title}</b><p>{text}</p></li>"
    for number, (color, (title, text)) in enumerate(zip(colors, steps, strict=True), start=1)
)
st.html(f'<ol class="langkah">{items}</ol>')
