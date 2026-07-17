"""
model.py
Fungsi-fungsi untuk training, evaluasi, prediksi, dan manajemen model ML.
Mendukung 4 algoritma: Decision Tree, KNN, Naive Bayes, SVM.
"""

import time
import os

import numpy as np
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


ALGORITHM_MAP = {
    "Decision Tree": DecisionTreeClassifier,
    "K-Nearest Neighbor": KNeighborsClassifier,
    "Naive Bayes": GaussianNB,
    "Support Vector Machine": SVC,
}

DEFAULT_MODEL_PATH = os.path.join("models", "trained_model.pkl")


def get_algorithm(name):
    """
    Buat instance estimator scikit-learn berdasarkan nama algoritma.

    Parameters:
        name: nama algoritma (key dari ALGORITHM_MAP)

    Returns:
        scikit-learn estimator instance
    """
    if name not in ALGORITHM_MAP:
        raise ValueError(f"Algoritma '{name}' tidak dikenali. Pilih dari: {list(ALGORITHM_MAP.keys())}")

    if name == "Support Vector Machine":
        return SVC(probability=True, random_state=42)
    elif name == "Decision Tree":
        return DecisionTreeClassifier(random_state=42)
    elif name == "K-Nearest Neighbor":
        return KNeighborsClassifier()
    else:
        return GaussianNB()


def split_data(df, target_col, test_size=0.2, random_state=42):
    """
    Split data menjadi train dan test set.

    Parameters:
        df: pandas DataFrame (sudah di-preprocessing)
        target_col: nama kolom target
        test_size: proporsi data uji (default 0.2)
        random_state: seed untuk reproducibility

    Returns:
        tuple: (X_train, X_test, y_train, y_test, feature_names)
    """
    feature_names = [col for col in df.columns if col != target_col]
    X = df[feature_names].values
    y = df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_test, y_train, y_test, feature_names


def train_model(X_train, y_train, algorithm_name):
    """
    Latih model ML dengan algoritma tertentu.

    Parameters:
        X_train: numpy array fitur training
        y_train: numpy array target training
        algorithm_name: nama algoritma

    Returns:
        tuple: (model, training_time_seconds)
    """
    model = get_algorithm(algorithm_name)

    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    return model, training_time


def evaluate_model(model, X_test, y_test):
    """
    Evaluasi performa model pada data uji.

    Parameters:
        model: trained scikit-learn model
        X_test: numpy array fitur test
        y_test: numpy array target test

    Returns:
        dict berisi metrik evaluasi:
            - accuracy, precision, recall, f1: float (0-1)
            - confusion_matrix: numpy array
            - y_pred: array prediksi
    """
    y_pred = model.predict(X_test)

    results = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "y_pred": y_pred,
    }

    return results


def predict_single(model, input_data):
    """
    Prediksi untuk satu data mahasiswa baru.

    Parameters:
        model: trained scikit-learn model
        input_data: numpy array 1D atau 2D (1 baris)

    Returns:
        tuple: (prediction, probability)
            - prediction: label prediksi (int)
            - probability: array probabilitas per kelas
    """
    if input_data.ndim == 1:
        input_data = input_data.reshape(1, -1)

    prediction = model.predict(input_data)[0]

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_data)[0]
    else:
        probability = None

    return prediction, probability


def save_model(model, filepath=None):
    """
    Simpan model ke file menggunakan joblib.

    Parameters:
        model: trained scikit-learn model
        filepath: path file output (default: models/trained_model.pkl)
    """
    filepath = filepath or DEFAULT_MODEL_PATH

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)


def load_model(filepath=None):
    """
    Muat model dari file.

    Parameters:
        filepath: path file model (default: models/trained_model.pkl)

    Returns:
        scikit-learn model atau None jika file tidak ditemukan
    """
    filepath = filepath or DEFAULT_MODEL_PATH

    if not os.path.exists(filepath):
        return None

    return joblib.load(filepath)


def compare_algorithms(X_train, X_test, y_train, y_test):
    """
    Latih dan evaluasi semua 4 algoritma, kembalikan perbandingan.

    Parameters:
        X_train, X_test, y_train, y_test: data split

    Returns:
        dict: {nama_algoritma: {accuracy, precision, recall, f1, training_time}}
    """
    results = {}

    for name in ALGORITHM_MAP:
        model, train_time = train_model(X_train, y_train, name)
        eval_result = evaluate_model(model, X_test, y_test)

        results[name] = {
            "accuracy": eval_result["accuracy"],
            "precision": eval_result["precision"],
            "recall": eval_result["recall"],
            "f1": eval_result["f1"],
            "training_time": train_time,
        }

    return results
