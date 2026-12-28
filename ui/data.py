"""Data dan perhitungan yang disimpan di cache Streamlit."""

import json

import pandas as pd
import streamlit as st

from planner.optimizer import Settings
from planner.predictor import ARTIFACTS, DurationPredictor
from planner.service import RoutePlan, plan_routes
from planner.stops import load_pool


@st.cache_resource(show_spinner=False)
def predictor() -> DurationPredictor:
    return DurationPredictor()


@st.cache_resource(show_spinner=False)
def pool() -> pd.DataFrame:
    return load_pool()


@st.cache_data(show_spinner=False)
def cover() -> dict:
    return json.loads((ARTIFACTS / "cover.json").read_text(encoding="utf-8"))


# Semua masukan ikut menjadi kunci cache, termasuk isi daftar titik. Aplikasi lama
# mengabaikan daftar titik, sehingga rute lama tampil lagi untuk titik yang berbeda.
@st.cache_data(show_spinner=False, max_entries=60)
def route_plan(
    depot: tuple[float, float], stops: pd.DataFrame, hour: int, day: int, settings: Settings
) -> RoutePlan:
    return plan_routes(predictor(), depot, stops, hour, day, settings)
