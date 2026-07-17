"""
Halaman Evaluasi Model
Menampilkan metrik evaluasi dan confusion matrix.
Opsional: perbandingan semua algoritma.
"""

import streamlit as st
import pandas as pd

from utils.helper import require_state, get_data, set_data
from utils.model import evaluate_model, compare_algorithms
from utils.visualization import plot_confusion_matrix, plot_algorithm_comparison


st.set_page_config(page_title="Evaluasi Model - EduPredict", layout="wide")

st.title("Evaluasi Model")
st.markdown("Lihat performa model yang telah dilatih dengan berbagai metrik evaluasi.")

st.divider()

if not require_state("trained_model"):
    st.stop()

model = get_data("trained_model")
X_test = get_data("X_test")
y_test = get_data("y_test")
algorithm_name = get_data("algorithm_name")
encoders = get_data("encoders")
target_col = get_data("target_col")

st.subheader(f"Evaluasi: {algorithm_name}")

results = evaluate_model(model, X_test, y_test)
set_data("evaluation_results", results)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Accuracy", f"{results['accuracy'] * 100:.2f}%")
with col2:
    st.metric("Precision", f"{results['precision'] * 100:.2f}%")
with col3:
    st.metric("Recall", f"{results['recall'] * 100:.2f}%")
with col4:
    st.metric("F1-Score", f"{results['f1'] * 100:.2f}%")

st.divider()

st.subheader("Confusion Matrix")

cm_labels = None
if encoders and target_col and target_col in encoders:
    cm_labels = list(encoders[target_col].classes_)

fig_cm = plot_confusion_matrix(results["confusion_matrix"], labels=cm_labels)
st.plotly_chart(fig_cm, use_container_width=True)

st.divider()

st.subheader("Perbandingan Semua Algoritma")
st.markdown("Bandingkan performa keempat algoritma pada dataset yang sama.")

if st.button("Jalankan Perbandingan", type="primary"):
    X_train = get_data("X_train")
    y_train = get_data("y_train")

    with st.spinner("Melatih semua algoritma untuk perbandingan..."):
        comparison = compare_algorithms(X_train, X_test, y_train, y_test)

    comparison_rows = []
    for name, metrics in comparison.items():
        comparison_rows.append({
            "Algoritma": name,
            "Accuracy (%)": f"{metrics['accuracy'] * 100:.2f}",
            "Precision (%)": f"{metrics['precision'] * 100:.2f}",
            "Recall (%)": f"{metrics['recall'] * 100:.2f}",
            "F1-Score (%)": f"{metrics['f1'] * 100:.2f}",
            "Waktu Training (s)": f"{metrics['training_time']:.4f}",
        })

    df_comparison = pd.DataFrame(comparison_rows)
    st.dataframe(df_comparison, use_container_width=True, hide_index=True)

    fig_comp = plot_algorithm_comparison(comparison)
    st.plotly_chart(fig_comp, use_container_width=True)

    best_algo = max(comparison, key=lambda x: comparison[x]["accuracy"])
    best_acc = comparison[best_algo]["accuracy"] * 100
    st.success(f"Algoritma dengan akurasi tertinggi: {best_algo} ({best_acc:.2f}%)")
