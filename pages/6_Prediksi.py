"""
Halaman Prediksi
Form input data mahasiswa baru untuk prediksi kelulusan.
"""

import streamlit as st
import pandas as pd
import numpy as np

from utils.helper import require_state, get_data
from utils.model import predict_single, load_model


st.set_page_config(page_title="Prediksi - EduPredict", layout="wide")

st.title("Prediksi Mahasiswa Baru")
st.markdown("Masukkan data mahasiswa untuk memprediksi status kelulusan.")

st.divider()

if not require_state("trained_model"):
    st.stop()

model = get_data("trained_model")
feature_names = get_data("feature_names")
encoders = get_data("encoders")
target_col = get_data("target_col")
scaler = get_data("scaler")
clean_data = get_data("clean_data")

if model is None:
    model = load_model()
    if model is None:
        st.error("Model tidak ditemukan. Silakan latih model terlebih dahulu.")
        st.stop()

st.subheader("Form Input Data Mahasiswa")

input_values = {}

field_config = {
    "Kehadiran": {"min": 0.0, "max": 100.0, "default": 80.0, "step": 1.0, "label": "Kehadiran (%)"},
    "Nilai_Tugas": {"min": 0.0, "max": 100.0, "default": 75.0, "step": 1.0, "label": "Nilai Tugas"},
    "Nilai_UTS": {"min": 0.0, "max": 100.0, "default": 70.0, "step": 1.0, "label": "Nilai UTS"},
    "Nilai_UAS": {"min": 0.0, "max": 100.0, "default": 70.0, "step": 1.0, "label": "Nilai UAS"},
    "Jam_Belajar": {"min": 0.0, "max": 15.0, "default": 3.0, "step": 0.5, "label": "Jam Belajar (per hari)"},
}

n_features = len(feature_names)
cols_per_row = 2

with st.form("prediction_form"):
    for i in range(0, n_features, cols_per_row):
        cols = st.columns(cols_per_row)
        for j, col in enumerate(cols):
            idx = i + j
            if idx >= n_features:
                break
            feat = feature_names[idx]

            with col:
                if feat in field_config:
                    config = field_config[feat]
                    input_values[feat] = st.number_input(
                        config["label"],
                        min_value=config["min"],
                        max_value=config["max"],
                        value=config["default"],
                        step=config["step"],
                        key=f"input_{feat}",
                    )
                else:
                    if clean_data is not None and feat in clean_data.columns:
                        col_min = float(clean_data[feat].min())
                        col_max = float(clean_data[feat].max())
                        col_mean = float(clean_data[feat].mean())
                    else:
                        col_min, col_max, col_mean = 0.0, 100.0, 50.0

                    input_values[feat] = st.number_input(
                        feat,
                        min_value=col_min,
                        max_value=col_max,
                        value=col_mean,
                        key=f"input_{feat}",
                    )

    submitted = st.form_submit_button("Prediksi", type="primary")

if submitted:
    st.divider()

    input_array = np.array([input_values[feat] for feat in feature_names])

    if scaler is not None:
        input_array = scaler.transform(input_array.reshape(1, -1)).flatten()

    prediction, probability = predict_single(model, input_array)

    label = prediction
    if encoders and target_col and target_col in encoders:
        encoder = encoders[target_col]
        label = encoder.inverse_transform([int(prediction)])[0]

    st.subheader("Hasil Prediksi")

    if str(label).lower() in ["lulus", "pass", "1"]:
        st.success(f"Hasil: Mahasiswa Diprediksi **LULUS**")
    else:
        st.error(f"Hasil: Mahasiswa Diprediksi **TIDAK LULUS**")

    if probability is not None:
        confidence = max(probability) * 100
        st.metric("Probabilitas / Confidence", f"{confidence:.1f}%")

        st.markdown("**Probabilitas per Kelas:**")
        if encoders and target_col and target_col in encoders:
            class_labels = encoders[target_col].classes_
        else:
            class_labels = [f"Kelas {i}" for i in range(len(probability))]

        prob_df = pd.DataFrame({
            "Kelas": class_labels,
            "Probabilitas (%)": [f"{p * 100:.1f}" for p in probability],
        })
        st.dataframe(prob_df, use_container_width=True, hide_index=True)

    st.divider()

    st.subheader("Download Hasil")

    result_data = {feat: [input_values[feat]] for feat in feature_names}
    result_data["Prediksi"] = [str(label)]
    if probability is not None:
        result_data["Confidence (%)"] = [f"{max(probability) * 100:.1f}"]

    result_df = pd.DataFrame(result_data)

    csv_data = result_df.to_csv(index=False)
    st.download_button(
        label="Download Hasil Prediksi (CSV)",
        data=csv_data,
        file_name="hasil_prediksi.csv",
        mime="text/csv",
    )
