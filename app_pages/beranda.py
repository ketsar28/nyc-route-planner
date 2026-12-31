import streamlit as st

from ui.komponen import component

PAGES = {"rute": "app_pages/rute.py", "durasi": "app_pages/durasi.py"}

_HOME = component("beranda")

with st.container(key="beranda"):
    opened = _HOME(key="beranda_isi", on_buka_change=lambda: None).buka

if opened in PAGES:
    st.switch_page(PAGES[opened])
