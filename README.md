# EduPredict

Aplikasi Prediksi Performa Akademik Mahasiswa Menggunakan Machine Learning Berbasis Streamlit.

## Deskripsi

EduPredict membantu dosen, guru, dan pihak akademik memprediksi status kelulusan mahasiswa
berdasarkan data akademik (kehadiran, nilai tugas, UTS, UAS, jam belajar) menggunakan
algoritma Machine Learning.

## Fitur

- Upload dataset CSV atau gunakan dataset contoh bawaan
- Preprocessing otomatis: hapus missing values, duplikat, encoding, normalisasi
- Visualisasi data: histogram, scatter plot, heatmap korelasi, pie chart
- Training model dengan 4 algoritma: Decision Tree, KNN, Naive Bayes, SVM
- Evaluasi model: accuracy, precision, recall, F1-score, confusion matrix
- Prediksi mahasiswa baru dengan probabilitas
- Perbandingan akurasi antar algoritma
- Download hasil prediksi ke CSV

## Instalasi

1. Pastikan Python 3.10+ sudah terinstall.

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Generate dataset contoh (opsional):

```bash
python generate_dataset.py
```

## Menjalankan Aplikasi

```bash
streamlit run app.py
```

Aplikasi akan terbuka di browser pada `http://localhost:8501`.

## Alur Penggunaan

1. **Upload Dataset** - Upload file CSV atau gunakan dataset contoh
2. **Preprocessing** - Bersihkan dan transformasi data
3. **Visualisasi** - Eksplorasi data melalui chart
4. **Training Model** - Pilih algoritma dan latih model
5. **Evaluasi** - Lihat performa model
6. **Prediksi** - Input data mahasiswa baru untuk prediksi

## Struktur Folder

```
edupredict/
├── app.py                     # Entry point dan dashboard
├── requirements.txt           # Dependencies
├── generate_dataset.py        # Script generator dataset
├── data/
│   └── student_data.csv       # Dataset contoh
├── models/
│   └── trained_model.pkl      # Model tersimpan
├── pages/
│   ├── 1_Upload_Dataset.py
│   ├── 2_Visualisasi_Data.py
│   ├── 3_Preprocessing.py
│   ├── 4_Training_Model.py
│   ├── 5_Evaluasi_Model.py
│   ├── 6_Prediksi.py
│   └── 7_Tentang_Aplikasi.py
└── utils/
    ├── __init__.py
    ├── helper.py
    ├── preprocessing.py
    ├── visualization.py
    └── model.py
```

## Teknologi

- Python 3.10+
- Streamlit
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- Joblib

## Algoritma

| Algoritma | Deskripsi |
|---|---|
| Decision Tree | Pohon keputusan (default/rekomendasi) |
| K-Nearest Neighbor | Klasifikasi berdasarkan tetangga terdekat |
| Naive Bayes | Klasifikasi probabilistik |
| Support Vector Machine | Klasifikasi hyperplane optimal |
