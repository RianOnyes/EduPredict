"""
Halaman Upload Dataset
Upload file CSV atau gunakan dataset contoh bawaan.
"""

import streamlit as st
import pandas as pd
import os

from utils.helper import set_data, check_state


st.set_page_config(page_title="Upload Dataset - EduPredict", layout="wide")

st.title("Upload Dataset")
st.markdown("Upload file CSV berisi data akademik mahasiswa, atau gunakan dataset contoh bawaan.")

st.divider()

st.subheader("Upload File CSV")
uploaded_file = st.file_uploader(
    "Pilih file CSV",
    type=["csv"],
    help="File harus berformat CSV dan tidak boleh kosong.",
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        if df.empty:
            st.error("File CSV kosong. Silakan upload file yang berisi data.")
        else:
            set_data("raw_data", df)
            set_data("clean_data", None)
            set_data("trained_model", None)
            set_data("evaluation_results", None)

            st.success(f"Dataset berhasil diupload: {df.shape[0]} baris, {df.shape[1]} kolom.")

    except Exception as e:
        st.error(f"Gagal membaca file: {e}")

st.divider()

st.subheader("Atau Gunakan Dataset Contoh")

sample_path = os.path.join("data", "student_data.csv")

if os.path.exists(sample_path):
    if st.button("Gunakan Dataset Contoh"):
        df = pd.read_csv(sample_path)
        set_data("raw_data", df)
        set_data("clean_data", None)
        set_data("trained_model", None)
        set_data("evaluation_results", None)

        st.success(f"Dataset contoh berhasil dimuat: {df.shape[0]} baris, {df.shape[1]} kolom.")
else:
    st.info(
        "Dataset contoh tidak ditemukan. "
        "Jalankan `python generate_dataset.py` untuk membuat dataset contoh, "
        "atau upload file CSV Anda sendiri."
    )

st.divider()

if check_state("raw_data"):
    df = st.session_state["raw_data"]

    st.subheader("Preview Data")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Jumlah Baris", f"{df.shape[0]:,}")
    with col2:
        st.metric("Jumlah Kolom", f"{df.shape[1]}")
    with col3:
        missing_total = df.isnull().sum().sum()
        st.metric("Total Missing Values", f"{missing_total:,}")

    st.markdown("**5 Baris Pertama:**")
    st.dataframe(df.head(5), use_container_width=True)

    st.markdown("**Tipe Data per Kolom:**")
    dtype_df = pd.DataFrame({
        "Kolom": df.columns,
        "Tipe Data": df.dtypes.astype(str).values,
        "Non-Null Count": df.notnull().sum().values,
        "Missing Values": df.isnull().sum().values,
    })
    st.dataframe(dtype_df, use_container_width=True, hide_index=True)
