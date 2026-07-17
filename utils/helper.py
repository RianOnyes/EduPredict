"""
helper.py
Fungsi utilitas umum untuk manajemen session state dan progres aplikasi.
"""

import streamlit as st


def check_state(key):
    """Cek apakah key tertentu ada di session_state dan tidak None."""
    return key in st.session_state and st.session_state[key] is not None


def get_data(key):
    """Ambil data dari session_state. Return None jika key tidak ditemukan."""
    return st.session_state.get(key, None)


def set_data(key, value):
    """Simpan data ke session_state."""
    st.session_state[key] = value


def get_progress():
    """
    Return dictionary status progres setiap tahap aplikasi.
    Digunakan oleh dashboard untuk menampilkan status.
    """
    return {
        "Dataset Diupload": check_state("raw_data"),
        "Preprocessing Selesai": check_state("clean_data"),
        "Model Dilatih": check_state("trained_model"),
        "Evaluasi Selesai": check_state("evaluation_results"),
    }


def require_state(key, message=None):
    """
    Guard function: tampilkan warning dan hentikan eksekusi halaman
    jika key belum tersedia di session_state.
    Return True jika state tersedia, False jika tidak.
    """
    if not check_state(key):
        default_messages = {
            "raw_data": "Dataset belum diupload. Silakan upload dataset terlebih dahulu di halaman Upload Dataset.",
            "clean_data": "Data belum melalui preprocessing. Silakan lakukan preprocessing terlebih dahulu.",
            "trained_model": "Model belum dilatih. Silakan latih model terlebih dahulu di halaman Training Model.",
            "evaluation_results": "Evaluasi belum dilakukan. Silakan latih model terlebih dahulu.",
        }
        msg = message or default_messages.get(key, f"Data '{key}' belum tersedia.")
        st.warning(msg)
        return False
    return True
