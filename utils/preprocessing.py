"""
preprocessing.py
Fungsi-fungsi preprocessing data: cleaning, encoding, normalisasi.
Setiap fungsi menerima DataFrame dan mengembalikan hasil beserta informasi perubahan.
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler


def remove_missing_values(df):
    """
    Hapus baris yang mengandung nilai kosong (NaN).

    Parameters:
        df: pandas DataFrame

    Returns:
        tuple: (df_clean, n_removed)
            - df_clean: DataFrame tanpa missing values
            - n_removed: jumlah baris yang dihapus
    """
    initial_count = len(df)
    df_clean = df.dropna().reset_index(drop=True)
    n_removed = initial_count - len(df_clean)
    return df_clean, n_removed


def remove_duplicates(df):
    """
    Hapus baris duplikat dari DataFrame.

    Parameters:
        df: pandas DataFrame

    Returns:
        tuple: (df_clean, n_removed)
            - df_clean: DataFrame tanpa duplikat
            - n_removed: jumlah baris duplikat yang dihapus
    """
    initial_count = len(df)
    df_clean = df.drop_duplicates().reset_index(drop=True)
    n_removed = initial_count - len(df_clean)
    return df_clean, n_removed


def encode_categorical(df, target_col=None):
    """
    Encode kolom kategorikal menggunakan LabelEncoder.

    Parameters:
        df: pandas DataFrame
        target_col: nama kolom target (opsional, akan di-encode juga)

    Returns:
        tuple: (df_encoded, encoders)
            - df_encoded: DataFrame dengan kolom kategorikal ter-encode
            - encoders: dict mapping nama kolom -> LabelEncoder instance
    """
    df_encoded = df.copy()
    encoders = {}

    categorical_cols = df_encoded.select_dtypes(include=["object", "category"]).columns.tolist()

    for col in categorical_cols:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
        encoders[col] = le

    return df_encoded, encoders


def normalize_data(df, method="minmax", exclude_cols=None):
    """
    Normalisasi kolom numerik menggunakan MinMaxScaler atau StandardScaler.

    Parameters:
        df: pandas DataFrame
        method: "minmax" untuk MinMaxScaler, "standard" untuk StandardScaler
        exclude_cols: list kolom yang tidak dinormalisasi (misal kolom target)

    Returns:
        tuple: (df_normalized, scaler)
            - df_normalized: DataFrame dengan kolom numerik ternormalisasi
            - scaler: scaler instance yang digunakan
    """
    df_normalized = df.copy()
    exclude_cols = exclude_cols or []

    numeric_cols = df_normalized.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cols_to_normalize = [col for col in numeric_cols if col not in exclude_cols]

    if not cols_to_normalize:
        return df_normalized, None

    if method == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()

    df_normalized[cols_to_normalize] = scaler.fit_transform(df_normalized[cols_to_normalize])

    return df_normalized, scaler


def get_preprocessing_summary(df_before, df_after):
    """
    Buat ringkasan perbandingan sebelum dan sesudah preprocessing.

    Parameters:
        df_before: DataFrame sebelum preprocessing
        df_after: DataFrame sesudah preprocessing

    Returns:
        dict dengan informasi perbandingan
    """
    return {
        "baris_sebelum": len(df_before),
        "baris_sesudah": len(df_after),
        "baris_dihapus": len(df_before) - len(df_after),
        "kolom_sebelum": len(df_before.columns),
        "kolom_sesudah": len(df_after.columns),
    }
