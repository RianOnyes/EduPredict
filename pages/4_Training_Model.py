"""
Halaman Training Model
Pilih algoritma, atur parameter, dan latih model klasifikasi.
"""

import streamlit as st

from utils.helper import require_state, get_data, set_data
from utils.model import split_data, train_model, save_model, ALGORITHM_MAP


st.set_page_config(page_title="Training Model - EduPredict", layout="wide")

st.title("Training Model")
st.markdown("Pilih algoritma machine learning dan latih model klasifikasi.")

st.divider()

if not require_state("clean_data"):
    st.stop()

df = get_data("clean_data")
target_col = get_data("target_col")

if target_col is None:
    for col_name in ["Target", "target", "Status", "status", "Label", "label"]:
        if col_name in df.columns:
            target_col = col_name
            break
    if target_col is None:
        target_col = df.columns[-1]

st.subheader("Konfigurasi Training")

col1, col2 = st.columns(2)

with col1:
    algorithm_name = st.selectbox(
        "Pilih Algoritma:",
        options=list(ALGORITHM_MAP.keys()),
        index=0,
        help="Decision Tree direkomendasikan sebagai default.",
    )

with col2:
    test_size = st.slider(
        "Proporsi Data Uji (%):",
        min_value=10,
        max_value=40,
        value=20,
        step=5,
        help="Persentase data yang digunakan untuk pengujian.",
    )

st.markdown(f"**Kolom Target:** `{target_col}`")

feature_cols = [col for col in df.columns if col != target_col]
st.markdown(f"**Fitur yang Digunakan ({len(feature_cols)}):** {', '.join(feature_cols)}")

st.divider()

if st.button("Latih Model", type="primary"):
    with st.spinner("Memproses data dan melatih model..."):
        X_train, X_test, y_train, y_test, feature_names = split_data(
            df, target_col, test_size=test_size / 100
        )

        st.markdown(f"**Data Training:** {len(X_train):,} baris")
        st.markdown(f"**Data Testing:** {len(X_test):,} baris")

        model, training_time = train_model(X_train, y_train, algorithm_name)

        save_model(model)

        set_data("trained_model", model)
        set_data("algorithm_name", algorithm_name)
        set_data("X_train", X_train)
        set_data("X_test", X_test)
        set_data("y_train", y_train)
        set_data("y_test", y_test)
        set_data("feature_names", feature_names)

        train_accuracy = model.score(X_train, y_train) * 100
        test_accuracy = model.score(X_test, y_test) * 100

        set_data("evaluation_results", None)

    st.divider()

    st.subheader("Hasil Training")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Algoritma", algorithm_name)
    with col2:
        st.metric("Waktu Training", f"{training_time:.3f} detik")
    with col3:
        st.metric("Akurasi Training", f"{train_accuracy:.1f}%")

    st.metric("Akurasi Testing", f"{test_accuracy:.1f}%")

    st.success(
        f"Model {algorithm_name} berhasil dilatih dan disimpan ke models/trained_model.pkl. "
        "Lanjutkan ke halaman Evaluasi Model untuk melihat metrik detail."
    )

elif get_data("trained_model") is not None:
    st.divider()
    st.subheader("Model yang Sudah Dilatih")
    st.markdown(f"**Algoritma:** {get_data('algorithm_name')}")
    st.info("Model sudah dilatih sebelumnya. Klik tombol di atas untuk melatih ulang.")
