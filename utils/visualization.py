"""
visualization.py
Fungsi-fungsi untuk membuat chart/visualisasi data menggunakan Plotly.
Setiap fungsi mengembalikan objek Plotly Figure agar interaktif dan modern.
"""

import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import pandas as pd
import numpy as np


def plot_histogram(df, column, bins=30):
    """
    Buat histogram interaktif untuk distribusi satu kolom numerik.
    """
    fig = px.histogram(
        df,
        x=column,
        nbins=bins,
        marginal="box",
        title=f"Distribusi {column}",
        color_discrete_sequence=["#3B82F6"],
        template="plotly_white"
    )
    fig.update_layout(
        title_font_size=16,
        title_font_family="Inter",
        xaxis_title=column,
        yaxis_title="Frekuensi",
        bargap=0.05
    )
    return fig


def plot_target_distribution(df, target_col):
    """
    Buat bar chart interaktif untuk distribusi kelas target (Lulus vs Tidak Lulus).
    """
    counts = df[target_col].value_counts().reset_index()
    counts.columns = [target_col, "Jumlah"]
    
    # Skema warna premium
    color_map = {"Lulus": "#10B981", "Tidak Lulus": "#EF4444"}
    
    fig = px.bar(
        counts,
        x=target_col,
        y="Jumlah",
        color=target_col,
        color_discrete_map=color_map,
        text="Jumlah",
        title=f"Distribusi {target_col}",
        template="plotly_white"
    )
    fig.update_layout(
        title_font_size=16,
        title_font_family="Inter",
        xaxis_title=target_col,
        yaxis_title="Jumlah Mahasiswa",
        showlegend=False
    )
    fig.update_traces(
        textposition="outside",
        textfont_size=12,
        textfont_family="Inter",
        cliponaxis=False
    )
    return fig


def plot_scatter(df, x_col, y_col, hue_col=None):
    """
    Buat scatter plot interaktif antara dua variabel numerik.
    """
    color_map = {"Lulus": "#10B981", "Tidak Lulus": "#EF4444"}
    
    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        color=hue_col,
        color_discrete_map=color_map if hue_col else None,
        opacity=0.7,
        trendline="ols" if not hue_col else None,
        title=f"Korelasi: {x_col} vs {y_col}",
        template="plotly_white"
    )
    fig.update_layout(
        title_font_size=16,
        title_font_family="Inter",
        xaxis_title=x_col,
        yaxis_title=y_col
    )
    fig.update_traces(marker=dict(size=8, line=dict(width=0.5, color="white")))
    return fig


def plot_correlation_heatmap(df):
    """
    Buat heatmap korelasi interaktif antar semua fitur numerik.
    """
    numeric_df = df.select_dtypes(include=["int64", "float64"])
    corr = numeric_df.corr()
    
    # Membuat anotasi teks
    z = corr.values
    x = list(corr.columns)
    y = list(corr.index)
    
    fig = ff.create_annotated_heatmap(
        z=z,
        x=x,
        y=y,
        annotation_text=np.round(z, 2).astype(str),
        colorscale="RdBu",
        zmin=-1,
        zmax=1
    )
    fig.update_layout(
        title="Heatmap Korelasi Antar Fitur",
        title_font_size=16,
        title_font_family="Inter",
        template="plotly_white",
        width=700,
        height=600
    )
    return fig


def plot_pie_chart(df, target_col):
    """
    Buat pie chart donat interaktif untuk proporsi kelas target.
    """
    counts = df[target_col].value_counts().reset_index()
    counts.columns = [target_col, "Jumlah"]
    
    color_map = {"Lulus": "#10B981", "Tidak Lulus": "#EF4444"}
    
    fig = px.pie(
        counts,
        names=target_col,
        values="Jumlah",
        color=target_col,
        color_discrete_map=color_map,
        hole=0.4,
        title=f"Proporsi {target_col}",
        template="plotly_white"
    )
    fig.update_layout(
        title_font_size=16,
        title_font_family="Inter"
    )
    fig.update_traces(
        textinfo="percent+label",
        textfont_size=12,
        textfont_family="Inter"
    )
    return fig


def plot_confusion_matrix(cm, labels=None):
    """
    Buat heatmap confusion matrix menggunakan Plotly.
    """
    if labels is None:
        labels = ["Negative", "Positive"]
        
    z = cm
    x = [f"Prediksi {lbl}" for lbl in labels]
    y = [f"Aktual {lbl}" for lbl in labels]
    
    fig = ff.create_annotated_heatmap(
        z=z,
        x=x,
        y=y,
        annotation_text=z.astype(str),
        colorscale="Blues"
    )
    fig.update_layout(
        title="Confusion Matrix",
        title_font_size=16,
        title_font_family="Inter",
        template="plotly_white",
        width=500,
        height=450
    )
    return fig


def plot_algorithm_comparison(results):
    """
    Buat bar chart interaktif perbandingan akurasi antar algoritma.
    """
    names = list(results.keys())
    accuracies = [results[name]["accuracy"] * 100 for name in names]
    
    df_compare = pd.DataFrame({
        "Algoritma": names,
        "Akurasi (%)": accuracies
    })
    
    fig = px.bar(
        df_compare,
        x="Algoritma",
        y="Akurasi (%)",
        text="Akurasi (%)",
        color="Algoritma",
        color_discrete_sequence=["#3B82F6", "#10B981", "#F59E0B", "#8B5CF6"],
        title="Perbandingan Akurasi Antar Algoritma",
        template="plotly_white"
    )
    fig.update_layout(
        title_font_size=16,
        title_font_family="Inter",
        xaxis_title="Algoritma",
        yaxis_title="Akurasi (%)",
        yaxis_range=[0, 105],
        showlegend=False
    )
    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
        textfont_size=12,
        textfont_family="Inter",
        cliponaxis=False
    )
    return fig
