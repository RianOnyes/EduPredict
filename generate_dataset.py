"""
generate_dataset.py
Script untuk menghasilkan dataset sintetis mahasiswa (5000+ baris).
Jalankan sekali: python generate_dataset.py
"""

import numpy as np
import pandas as pd
import os


def generate_student_data(n_samples=5500, random_state=42):
    """
    Generate dataset sintetis performa akademik mahasiswa.
    Logika target: mahasiswa dinyatakan Lulus jika skor komposit >= threshold.

    Parameters:
        n_samples: jumlah baris data
        random_state: seed untuk reproducibility

    Returns:
        pandas DataFrame
    """
    rng = np.random.RandomState(random_state)

    kehadiran = rng.normal(loc=75, scale=15, size=n_samples).clip(10, 100).round(1)
    nilai_tugas = rng.normal(loc=70, scale=12, size=n_samples).clip(0, 100).round(1)
    nilai_uts = rng.normal(loc=65, scale=15, size=n_samples).clip(0, 100).round(1)
    nilai_uas = rng.normal(loc=68, scale=14, size=n_samples).clip(0, 100).round(1)
    jam_belajar = rng.exponential(scale=3, size=n_samples).clip(0.5, 12).round(1)

    skor = (
        kehadiran * 0.15
        + nilai_tugas * 0.20
        + nilai_uts * 0.25
        + nilai_uas * 0.30
        + jam_belajar * 1.5
    )

    noise = rng.normal(0, 3, size=n_samples)
    skor_final = skor + noise

    threshold = np.percentile(skor_final, 35)
    target = np.where(skor_final >= threshold, "Lulus", "Tidak Lulus")

    df = pd.DataFrame({
        "Kehadiran": kehadiran,
        "Nilai_Tugas": nilai_tugas,
        "Nilai_UTS": nilai_uts,
        "Nilai_UAS": nilai_uas,
        "Jam_Belajar": jam_belajar,
        "Target": target,
    })

    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_student_data()
    df.to_csv("data/student_data.csv", index=False)
    print(f"Dataset berhasil dibuat: {len(df)} baris")
    print(f"Distribusi target:\n{df['Target'].value_counts()}")
