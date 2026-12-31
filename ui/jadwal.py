"""Tabel jadwal ringan. Tabel bawaan Streamlit mengunduh 1,2 MB dan sempit di HP."""

from html import escape

import pandas as pd
import streamlit as st


def schedule_table(table: pd.DataFrame, label: str, minor: tuple[str, ...] = ()) -> None:
    """Satu baris per persinggahan. Kolom `minor` disembunyikan di HP."""
    marks = [' class="tambahan"' if name in minor else "" for name in table.columns]
    heads = "".join(
        f'<th scope="col"{mark}>{escape(str(name))}</th>'
        for name, mark in zip(table.columns, marks, strict=True)
    )
    rows = "".join(
        "<tr>"
        + "".join(
            f"<td{mark}>{escape(str(value))}</td>" for value, mark in zip(row, marks, strict=True)
        )
        + "</tr>"
        for row in table.itertuples(index=False)
    )
    st.html(
        f'<div class="jadwal" tabindex="0"><table aria-label="{escape(label)}">'
        f"<thead><tr>{heads}</tr></thead><tbody>{rows}</tbody></table></div>"
    )
