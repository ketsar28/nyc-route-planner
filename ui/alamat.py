"""Kotak pencarian alamat dengan saran saat mengetik."""

from collections.abc import Callable

from ui.komponen import component

_SEARCH = component("alamat")


def address_box(label: str, on_pick: Callable[[], None], key: str) -> None:
    """Mengirim {"label", "latitude", "longitude"} lewat st.session_state[key].picked."""
    _SEARCH(key=key, data={"label": label}, on_picked_change=on_pick)
