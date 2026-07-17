"""
Halaman Visualisasi Data
Menampilkan berbagai chart untuk eksplorasi data yang sudah di-preprocessing.
"""

import streamlit as st

from utils.helper import require_state, get_data
from utils.visualization import (
    plot_histogram,
    plot_target_distribution,
    plot_scatter,
    plot_correlation_heatmap,
    plot_pie_chart,
)


st.set_page_config(page_title="Visualisasi Data - EduPredict", layout="wide")

st.title("Visualisasi Data")
st.markdown("Eksplorasi data melalui berbagai chart dan grafik.")

st.divider()

if not require_state("clean_data"):
    st.stop()

df = get_data("clean_data")
raw_df = get_data("raw_data")

display_df = raw_df if raw_df is not None else df

numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

target_col = None
for col_name in ["Target", "target", "Status", "status", "Label", "label"]:
    if col_name in display_df.columns:
        target_col = col_name
        break

st.subheader("Histogram Distribusi Nilai")

if numeric_cols:
    selected_hist_col = st.selectbox(
        "Pilih kolom untuk histogram:",
        options=numeric_cols,
        key="hist_col",
    )
    fig_hist = plot_histogram(df, selected_hist_col)
    st.plotly_chart(fig_hist, use_container_width=True)
else:
    st.info("Tidak ada kolom numerik untuk ditampilkan.")

st.divider()

st.subheader("Distribusi Kelas Target")

if target_col is not None and target_col in display_df.columns:
    fig_dist = plot_target_distribution(display_df, target_col)
    st.plotly_chart(fig_dist, use_container_width=True)
else:
    st.info("Kolom target tidak ditemukan dalam dataset.")

st.divider()

st.subheader("Scatter Plot")

if len(numeric_cols) >= 2:
    col1, col2 = st.columns(2)
    with col1:
        x_col = st.selectbox("Sumbu X:", options=numeric_cols, index=0, key="scatter_x")
    with col2:
        default_y = 1 if len(numeric_cols) > 1 else 0
        y_col = st.selectbox("Sumbu Y:", options=numeric_cols, index=default_y, key="scatter_y")

    hue = target_col if target_col and target_col in display_df.columns else None
    scatter_df = display_df if hue else df
    fig_scatter = plot_scatter(scatter_df, x_col, y_col, hue_col=hue)
    st.plotly_chart(fig_scatter, use_container_width=True)
else:
    st.info("Minimal 2 kolom numerik diperlukan untuk scatter plot.")

st.divider()

st.subheader("Heatmap Korelasi")

if len(numeric_cols) >= 2:
    fig_heatmap = plot_correlation_heatmap(df)
    st.plotly_chart(fig_heatmap, use_container_width=True)
else:
    st.info("Minimal 2 kolom numerik diperlukan untuk heatmap korelasi.")

st.divider()

st.subheader("Pie Chart Proporsi Target")

if target_col is not None and target_col in display_df.columns:
    fig_pie = plot_pie_chart(display_df, target_col)
    st.plotly_chart(fig_pie, use_container_width=True)
else:
    st.info("Kolom target tidak ditemukan dalam dataset.")
