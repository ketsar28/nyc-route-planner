"""Angka bergulir dan grafik batang yang bergerak saat nilainya berubah."""

from collections.abc import Callable

import numpy as np

from ui.komponen import component

_NUMBERS = component("angka")
_BARS = component("grafik")


def number_cards(items: list[dict], key: str, jump: int = 0) -> None:
    """Kartu angka. Tiap isi: label, nilai, catatan, dan baik (ditonjolkan bila True).

    Nilai `jump` yang baru menggulir layar ke kartu ini bila letaknya masih di bawah layar.
    """
    _NUMBERS(key=key, data={"gaya": "kartu", "isi": items, "lompat": jump})


def big_number(value: str, note: str, key: str) -> None:
    _NUMBERS(key=key, data={"gaya": "besar", "isi": [{"nilai": value, "catatan": note}]})


def hourly_chart(
    seconds: np.ndarray, selected: int, summary: str, on_pick: Callable[[], None], key: str
) -> None:
    """Durasi menurut jam berangkat. Jam yang diklik tersedia di st.session_state[key].jam."""
    data = {
        "jenis": "jam",
        "menit": (seconds / 60).round(1).tolist(),
        "dipilih": selected,
        "keterangan": summary,
    }
    _BARS(key=key, data=data, on_jam_change=on_pick)


def factor_chart(factors: dict[str, float], summary: str, key: str) -> None:
    """Faktor yang memperlambat ke kanan, yang mempercepat ke kiri."""
    values = [(name, round(value, 1), f"{value:+.0f}%") for name, value in factors.items()]
    _BARS(
        key=key,
        data={"jenis": "faktor", "nilai": values, "keterangan": summary},
        on_jam_change=lambda: None,
    )


def importance_chart(importance: dict[str, float], summary: str, key: str) -> None:
    """Porsi peran tiap faktor di seluruh model."""
    ranked = sorted(importance.items(), key=lambda item: -item[1])
    values = [(name, round(value, 1), f"{value:.0f}%") for name, value in ranked]
    _BARS(
        key=key,
        data={"jenis": "faktor", "nilai": values, "keterangan": summary, "satuWarna": True},
        on_jam_change=lambda: None,
    )
