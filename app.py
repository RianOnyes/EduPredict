"""
EduPredict - Aplikasi Prediksi Performa Akademik Mahasiswa
Entry point dan halaman dashboard utama.
"""

import streamlit as st
import pandas as pd
import os

from utils.helper import check_state, get_data, get_progress


st.set_page_config(
    page_title="EduPredict",
    page_icon="mortarboard",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_dashboard():
    """Render halaman dashboard utama."""

    st.title("EduPredict")
    st.subheader("Aplikasi Prediksi Performa Akademik Mahasiswa")
    st.markdown(
        "Aplikasi berbasis Machine Learning untuk membantu pihak akademik "
        "memprediksi status kelulusan mahasiswa berdasarkan data akademik."
    )

    st.divider()

    st.subheader("Status Progres")
    progress = get_progress()

    col1, col2, col3, col4 = st.columns(4)

    status_items = [
        ("Dataset Diupload", col1),
        ("Preprocessing Selesai", col2),
        ("Model Dilatih", col3),
        ("Evaluasi Selesai", col4),
    ]

    for label, col in status_items:
        is_done = progress[label]
        with col:
            st.metric(
                label=label,
                value="Selesai" if is_done else "Belum",
            )

    st.divider()


    if check_state("raw_data"):
        st.subheader("Ringkasan Dataset")
        df = get_data("raw_data")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Jumlah Mahasiswa", f"{len(df):,}")

        numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
        if len(numeric_cols) > 0:
            with col2:
                avg_val = df[numeric_cols].mean().mean()
                st.metric("Rata-rata Nilai", f"{avg_val:.1f}")


        target_col = None
        for col_name in ["Target", "target", "Status", "status", "Label", "label"]:
            if col_name in df.columns:
                target_col = col_name
                break

        if target_col is not None:
            with col3:
                target_values = df[target_col].value_counts(normalize=True)
                lulus_keywords = ["Lulus", "lulus", "Pass", "pass", "1", 1]
                lulus_rate = 0
                for keyword in lulus_keywords:
                    if keyword in target_values.index:
                        lulus_rate = target_values[keyword] * 100
                        break
                st.metric("Tingkat Kelulusan", f"{lulus_rate:.1f}%")

        st.subheader("Preview Data")
        st.dataframe(df.head(10), use_container_width=True)

    else:
        st.info(
            "Belum ada dataset yang diupload. "
            "Silakan buka halaman Upload Dataset untuk memulai."
        )

    st.divider()
    st.subheader("Panduan Penggunaan")

    steps = [
        ("1. Upload Dataset", "Upload file CSV berisi data akademik mahasiswa."),
        ("2. Preprocessing", "Bersihkan data dari missing values, duplikat, lalu encode dan normalisasi."),
        ("3. Visualisasi", "Eksplorasi data melalui chart dan grafik interaktif."),
        ("4. Training Model", "Pilih algoritma ML dan latih model klasifikasi."),
        ("5. Evaluasi", "Lihat performa model: akurasi, precision, recall, F1-score."),
        ("6. Prediksi", "Prediksi status kelulusan mahasiswa baru berdasarkan model."),
    ]

    for title, desc in steps:
        st.markdown(f"**{title}** - {desc}")


if __name__ == "__main__":
    render_dashboard()
else:
    render_dashboard()
