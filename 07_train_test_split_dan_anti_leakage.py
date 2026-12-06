"""
Tahap 12 Checklist Tech-Stack ASAH: Pembagian Data Train/Test & Pencegahan Data Leakage
Capstone Project Asah 2026 - Tim A26-CS153 (Warung Sembako Mbak Hesti)

Prinsip Anti-Leakage yang Diterapkan:
1. Stratified 80/20 split (100 Train / 26 Test) berbasis status_stok agar proporsi Habis/Menipis/Normal seimbang.
2. Zero overlap product_id antara Train dan Test (diverifikasi dengan assertion).
3. Fitur input hanya numerik snapshot murni (status_stok & identitas tidak dimasukkan -> anti rule leakage).
4. StandardScaler di-fit HANYA pada X_train melalui Scikit-learn Pipeline, lalu di-transform pada X_test.
5. Evaluasi Out-of-Sample pada X_test untuk KMeans & Agglomerative (via NearestCentroid) + simpan pipeline .joblib.

Cara menjalankan:
    python -m pip install pandas numpy scikit-learn joblib
    python 07_train_test_split_dan_anti_leakage.py
"""

from pathlib import Path
import numpy as np
import pandas as pd

try:
    import joblib
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans, AgglomerativeClustering
    from sklearn.neighbors import NearestCentroid
    from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
except ImportError as exc:
    raise SystemExit(
        f"Library belum terinstal ({exc}). Jalankan dulu:\n"
        "    python -m pip install pandas numpy scikit-learn joblib"
    ) from exc

BASE_DIR = Path(__file__).resolve().parent
MASTER_PATH = BASE_DIR / "master_produk_persediaan.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts_model"
ARTIFACT_DIR.mkdir(exist_ok=True)

FEATURE_COLS = ["jumlah_stok", "batas_minimum", "selisih_stok", "rasio_stok_minimum"]


def prepare_splits():
    master = pd.read_csv(MASTER_PATH)
    fisik = master[master["jenis_pengelolaan"] == "fisik"].copy().reset_index(drop=True)

    # Stratified split 80% Train / 20% Test berdasarkan status_stok (hanya untuk menjaga keseimbangan distribusi)
    train_df, test_df = train_test_split(
        fisik,
        test_size=0.20,
        random_state=42,
        stratify=fisik["status_stok"],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # =========================================================================
    # ASSERTION PENCEGAHAN DATA LEAKAGE
    # =========================================================================
    overlap = set(train_df["product_id"]).intersection(set(test_df["product_id"]))
    assert len(overlap) == 0, f"DATA LEAKAGE: product_id overlap = {overlap}"
    assert "status_stok" not in FEATURE_COLS, "RULE LEAKAGE: status_stok tidak boleh masuk fitur!"
    assert "Non-Fisik" not in train_df["status_stok"].values and "Non-Fisik" not in test_df["status_stok"].values
    assert train_df[FEATURE_COLS].isna().sum().sum() == 0
    assert test_df[FEATURE_COLS].isna().sum().sum() == 0

    train_df.to_csv(ARTIFACT_DIR / "train_clustering_80pct.csv", index=False)
    test_df.to_csv(ARTIFACT_DIR / "test_clustering_20pct.csv", index=False)

    print("=" * 78)
    print("1. PEMBAGIAN DATA TRAIN / TEST (80/20 STRATIFIED) & AUDIT ANTI-LEAKAGE")
    print("=" * 78)
    print(f"Total SKU Fisik : {len(fisik)}")
    print(f"Train Set (80%) : {len(train_df)} SKU -> {train_df['status_stok'].value_counts().to_dict()}")
    print(f"Test Set  (20%) : {len(test_df)} SKU -> {test_df['status_stok'].value_counts().to_dict()}")
    print("Audit Overlap product_id Train vs Test : 0 duplikat (AMAN)")
    print("Audit Rule Leakage (status_stok)       : Tidak termasuk dalam FEATURE_COLS (AMAN)")
    return fisik, train_df, test_df


def evaluate_leakage_free(fisik: pd.DataFrame, train_df: pd.DataFrame, test_df: pd.DataFrame):
    print("\n" + "=" * 78)
    print("2. EVALUASI GENERALISASI MODEL PADA DATA TEST (FIT SCALER HANYA DI TRAIN)")
    print("=" * 78)

    X_train = train_df[FEATURE_COLS].copy()
    X_test = test_df[FEATURE_COLS].copy()

    # Fit scaler HANYA pada X_train!
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)  # HANYA transform, BUKAN fit_transform!

    print("\nStatistik Scaler (di-fit khusus pada X_train):")
    scaler_stats = pd.DataFrame(
        {"train_mean": np.round(scaler.mean_, 3), "train_std": np.round(scaler.scale_, 3)},
        index=FEATURE_COLS,
    )
    print(scaler_stats.to_string())

    rows = []
    for k in range(2, 7):
        # --- KMeans (Pipeline anti-leakage) ---
        km_pipe = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("kmeans", KMeans(n_clusters=k, random_state=42, n_init=20)),
            ]
        )
        km_pipe.fit(X_train)
        train_lbl_km = km_pipe.predict(X_train)
        test_lbl_km = km_pipe.predict(X_test)

        # --- Agglomerative (fit di X_train_scaled; generalisasi X_test via NearestCentroid) ---
        agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
        train_lbl_agg = agg.fit_predict(X_train_scaled)
        nc = NearestCentroid()
        nc.fit(X_train_scaled, train_lbl_agg)
        test_lbl_agg = nc.predict(X_test_scaled)

        rows.append(
            {
                "Algoritma": "KMeans",
                "k": k,
                "Train_Silhouette": round(silhouette_score(X_train_scaled, train_lbl_km), 4),
                "Test_Silhouette": round(silhouette_score(X_test_scaled, test_lbl_km), 4),
                "Train_DBI": round(davies_bouldin_score(X_train_scaled, train_lbl_km), 4),
                "Test_DBI": round(davies_bouldin_score(X_test_scaled, test_lbl_km), 4),
            }
        )
        rows.append(
            {
                "Algoritma": "Agglomerative+NearestCentroid",
                "k": k,
                "Train_Silhouette": round(silhouette_score(X_train_scaled, train_lbl_agg), 4),
                "Test_Silhouette": round(silhouette_score(X_test_scaled, test_lbl_agg), 4),
                "Train_DBI": round(davies_bouldin_score(X_train_scaled, train_lbl_agg), 4),
                "Test_DBI": round(davies_bouldin_score(X_test_scaled, test_lbl_agg), 4),
            }
        )

    res_df = pd.DataFrame(rows)
    print("\nTabel Perbandingan Generalisasi Train vs Test (Out-of-Sample):")
    print(res_df.to_string(index=False))

    # Uji konsistensi hold-out KMeans k=4: prediksi pipeline(train) pada X_test vs fit penuh pada semua data
    best_pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=4, random_state=42, n_init=20)),
        ]
    )
    best_pipe.fit(X_train)
    pred_test_from_train = best_pipe.predict(X_test)

    full_pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=4, random_state=42, n_init=20)),
        ]
    )
    full_pipe.fit(fisik[FEATURE_COLS])
    pred_test_from_full = full_pipe.predict(X_test)

    ari_holdout = adjusted_rand_score(pred_test_from_full, pred_test_from_train)
    print(f"\nKonsistensi Hold-Out KMeans k=4 (ARI prediksi model Train vs model Full di X_test): {ari_holdout:.4f}")

    # Simpan pipeline siap pakai untuk serving FastAPI AE-1 (bebas leakage & bebas train-serving skew)
    out_model = ARTIFACT_DIR / "kmeans_pipeline_leakage_free.joblib"
    joblib.dump(best_pipe, out_model)
    print(f"\nArtefak tersimpan:")
    print(f"  - {ARTIFACT_DIR / 'train_clustering_80pct.csv'} (100 SKU)")
    print(f"  - {ARTIFACT_DIR / 'test_clustering_20pct.csv'} (26 SKU)")
    print(f"  - {out_model} (Pipeline StandardScaler + KMeans siap serving FastAPI)")


if __name__ == "__main__":
    fisik_df, tr_df, te_df = prepare_splits()
    evaluate_leakage_free(fisik_df, tr_df, te_df)
