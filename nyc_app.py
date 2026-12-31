"""Pintu masuk aplikasi web. Jalankan dengan: streamlit run nyc_app.py"""

import streamlit as st

from ui.bilah import top_bar
from ui.tata_letak import footer, load_style

st.set_page_config(page_title="NYC Route Planner", page_icon="static/logo.svg", layout="wide")
st.logo("static/nama.svg", size="large")

page = st.navigation(
    [
        st.Page("app_pages/beranda.py", title="Beranda", default=True),
        st.Page("app_pages/rute.py", title="Rute armada", url_path="rute"),
        st.Page("app_pages/durasi.py", title="Durasi perjalanan", url_path="durasi"),
        st.Page("app_pages/cara_kerja.py", title="Cara kerja", url_path="cara-kerja"),
    ],
    position="top",
)

load_style()
top_bar()
page.run()
footer()
