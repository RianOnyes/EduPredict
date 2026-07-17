"""
Halaman Preprocessing
Membersihkan dan mentransformasi data secara bertahap.
"""

import streamlit as st
import pandas as pd

from utils.helper import require_state, get_data, set_data
from utils.preprocessing import (
    remove_missing_values,
    remove_duplicates,
    encode_categorical,
    normalize_data,
    get_preprocessing_summary,
)


st.set_page_config(page_title="Preprocessing - EduPredict", layout="wide")

st.title("Data Preprocessing")
st.markdown("Bersihkan dan transformasi data sebelum digunakan untuk training model.")

st.divider()

if not require_state("raw_data"):
    st.stop()

df_raw = get_data("raw_data")

st.subheader("Data Sebelum Preprocessing")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Jumlah Baris", f"{len(df_raw):,}")
with col2:
    st.metric("Jumlah Kolom", f"{len(df_raw.columns)}")
with col3:
    st.metric("Total Missing Values", f"{df_raw.isnull().sum().sum():,}")

st.dataframe(df_raw.head(5), use_container_width=True)

st.divider()

st.subheader("Konfigurasi Preprocessing")

target_options = df_raw.columns.tolist()
target_col = st.selectbox(
    "Pilih kolom target (label klasifikasi):",
    options=target_options,
    index=target_options.index("Target") if "Target" in target_options else 0,
)

normalize_method = st.radio(
    "Metode Normalisasi:",
    options=["MinMax Scaler", "Standard Scaler", "Tanpa Normalisasi"],
    horizontal=True,
)

st.divider()

if st.button("Jalankan Preprocessing", type="primary"):
    df = df_raw.copy()

    st.markdown("**Langkah 1: Hapus Missing Values**")
    df, n_missing = remove_missing_values(df)
    st.write(f"Baris dihapus karena missing values: {n_missing}")

    st.markdown("**Langkah 2: Hapus Duplikat**")
    df, n_duplicates = remove_duplicates(df)
    st.write(f"Baris duplikat dihapus: {n_duplicates}")

    st.markdown("**Langkah 3: Encode Kolom Kategorikal**")
    df, encoders = encode_categorical(df, target_col=target_col)
    encoded_cols = list(encoders.keys())
    if encoded_cols:
        st.write(f"Kolom yang di-encode: {', '.join(encoded_cols)}")
        for col_name, encoder in encoders.items():
            st.write(f"  {col_name}: {dict(zip(encoder.classes_, encoder.transform(encoder.classes_)))}")
    else:
        st.write("Tidak ada kolom kategorikal yang perlu di-encode.")

    st.markdown("**Langkah 4: Normalisasi**")
    if normalize_method != "Tanpa Normalisasi":
        method = "minmax" if normalize_method == "MinMax Scaler" else "standard"
        df, scaler = normalize_data(df, method=method, exclude_cols=[target_col])
        st.write(f"Normalisasi diterapkan: {normalize_method}")
        set_data("scaler", scaler)
    else:
        st.write("Normalisasi dilewati.")
        set_data("scaler", None)

    set_data("clean_data", df)
    set_data("encoders", encoders)
    set_data("target_col", target_col)

    set_data("trained_model", None)
    set_data("evaluation_results", None)

    st.divider()

    st.subheader("Data Sesudah Preprocessing")
    summary = get_preprocessing_summary(df_raw, df)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Jumlah Baris", f"{summary['baris_sesudah']:,}")
    with col2:
        st.metric("Baris Dihapus", f"{summary['baris_dihapus']:,}")
    with col3:
        st.metric("Missing Values", "0")

    st.dataframe(df.head(5), use_container_width=True)
    st.success("Preprocessing selesai. Data siap untuk training model.")

elif get_data("clean_data") is not None:
    st.divider()
    st.subheader("Data Hasil Preprocessing (Sebelumnya)")
    df_clean = get_data("clean_data")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Jumlah Baris", f"{len(df_clean):,}")
    with col2:
        st.metric("Jumlah Kolom", f"{len(df_clean.columns)}")

    st.dataframe(df_clean.head(5), use_container_width=True)
    st.info("Data sudah di-preprocessing. Klik tombol di atas untuk menjalankan ulang.")
