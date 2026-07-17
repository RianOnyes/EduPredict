"""
Halaman Tentang Aplikasi
Informasi mengenai proyek, pembuat, dan teknologi yang digunakan.
"""

import streamlit as st


st.set_page_config(page_title="Tentang Aplikasi - EduPredict", layout="wide")

st.title("Tentang Aplikasi")

st.divider()

st.subheader("EduPredict")
st.markdown(
    "**EduPredict: Aplikasi Prediksi Performa Akademik Mahasiswa "
    "Menggunakan Machine Learning Berbasis Streamlit**"
)

st.divider()

st.subheader("Deskripsi")
st.markdown(
    """
    EduPredict adalah aplikasi web berbasis Streamlit yang dirancang untuk membantu
    dosen, guru, dan pihak akademik dalam memprediksi status kelulusan mahasiswa
    berdasarkan data akademik. Aplikasi ini menggunakan algoritma Machine Learning
    untuk melakukan klasifikasi (Lulus / Tidak Lulus) berdasarkan fitur-fitur
    seperti kehadiran, nilai tugas, nilai UTS, nilai UAS, dan jam belajar.
    """
)

st.divider()

st.subheader("Fitur Utama")

features = [
    ("Upload Dataset", "Upload file CSV berisi data akademik atau gunakan dataset contoh."),
    ("Preprocessing", "Pembersihan data otomatis: hapus missing values, duplikat, encoding, normalisasi."),
    ("Visualisasi Data", "Histogram, scatter plot, heatmap korelasi, pie chart, dan distribusi target."),
    ("Training Model", "Pilih dari 4 algoritma: Decision Tree, KNN, Naive Bayes, SVM."),
    ("Evaluasi Model", "Metrik lengkap: accuracy, precision, recall, F1-score, confusion matrix."),
    ("Prediksi", "Input data mahasiswa baru dan dapatkan prediksi kelulusan beserta probabilitas."),
    ("Perbandingan Algoritma", "Bandingkan performa keempat algoritma dalam satu tabel dan grafik."),
    ("Download Hasil", "Unduh hasil prediksi dalam format CSV."),
]

for title, desc in features:
    st.markdown(f"- **{title}**: {desc}")

st.divider()

st.subheader("Teknologi yang Digunakan")

tech_items = [
    ("Python 3.10+", "Bahasa pemrograman utama"),
    ("Streamlit", "Framework web UI"),
    ("Pandas & NumPy", "Manipulasi dan analisis data"),
    ("Scikit-learn", "Algoritma machine learning dan metrik evaluasi"),
    ("Matplotlib & Seaborn", "Visualisasi data"),
    ("Joblib", "Penyimpanan dan pemuatan model"),
]

for tech, desc in tech_items:
    st.markdown(f"- **{tech}** - {desc}")

st.divider()

st.subheader("Algoritma yang Tersedia")
st.markdown(
    """
    | Algoritma | Deskripsi |
    |---|---|
    | Decision Tree | Algoritma berbasis pohon keputusan, mudah diinterpretasi |
    | K-Nearest Neighbor | Klasifikasi berdasarkan kedekatan dengan data tetangga |
    | Naive Bayes | Klasifikasi probabilistik berbasis Teorema Bayes |
    | Support Vector Machine | Klasifikasi dengan mencari hyperplane optimal |
    """
)

