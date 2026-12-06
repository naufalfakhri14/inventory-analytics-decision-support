"""
Tahap 10 Checklist Tech-Stack ASAH: Feature Engineering, Transformasi, Penskalaan, & Pelabelan Cluster
Capstone Project Asah 2026 - Tim A26-CS153 (Warung Sembako Mbak Hesti)

Input  : master_produk_persediaan.csv
Output : Folder ./artifacts_model/ berisi:
         - features_engineered_raw.csv       (126 SKU fisik + fitur hasil feature engineering)
         - features_scaled_scenario_a.csv    (matriks fitur terskala Skenario A: Kondisi Stok Murni)
         - features_scaled_scenario_b.csv    (matriks fitur terskala Skenario B: Kondisi + log1p Nilai)
         - preprocessor_scenario_a.joblib    (pipeline preprocessing konsisten untuk FastAPI AE-1)
         - preprocessor_scenario_b.joblib    (pipeline preprocessing Skenario B)
         - labeled_inventory_clusters.csv    (hasil pelabelan interpretatif berbasis centroid)

Cara menjalankan:
    python -m pip install pandas numpy scikit-learn joblib
    python 06_feature_engineering_dan_transformasi.py
"""

from pathlib import Path
import numpy as np
import pandas as pd

try:
    import joblib
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, davies_bouldin_score
except ImportError as exc:
    raise SystemExit(
        f"Library belum terinstal ({exc}). Jalankan dulu:\n"
        "    python -m pip install pandas numpy scikit-learn joblib"
    ) from exc

BASE_DIR = Path(__file__).resolve().parent
MASTER_PATH = BASE_DIR / "master_produk_persediaan.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts_model"
ARTIFACT_DIR.mkdir(exist_ok=True)


def engineer_features(master_df: pd.DataFrame) -> pd.DataFrame:
    """
    1. Menyaring khusus produk fisik (mengecualikan layanan digital non_fisik).
    2. Membentuk fitur domain persediaan yang 100% terhitung eksak dari snapshot.
    """
    df = master_df[master_df["jenis_pengelolaan"] == "fisik"].copy().reset_index(drop=True)

    # Pembentukan fitur domain (recompute eksplisit agar reproducible & anti skew)
    df["selisih_stok"] = df["jumlah_stok"] - df["batas_minimum"]
    df["rasio_stok_minimum"] = np.round(df["jumlah_stok"] / df["batas_minimum"], 4)
    df["nilai_persediaan"] = df["jumlah_stok"] * df["harga_beli_satuan_aktual"]
    df["log1p_nilai_persediaan"] = np.round(np.log1p(df["nilai_persediaan"]), 4)

    # Validasi ketiadaan NaN & Inf pada fitur model
    model_cols = [
        "jumlah_stok",
        "batas_minimum",
        "selisih_stok",
        "rasio_stok_minimum",
        "nilai_persediaan",
        "log1p_nilai_persediaan",
    ]
    assert df[model_cols].isna().sum().sum() == 0, "Ada NaN pada fitur model!"
    assert np.isfinite(df[model_cols].values).all(), "Ada nilai Inf pada fitur model!"
    return df


def build_preprocessors():
    """
    Membangun Scikit-learn Pipeline/ColumnTransformer agar transformasi saat
    training (DS) dan serving di FastAPI (AE-1) identik 100%.
    """
    # Skenario A: 4 fitur kondisi stok murni -> StandardScaler (z-score)
    feats_a = ["jumlah_stok", "batas_minimum", "selisih_stok", "rasio_stok_minimum"]
    prep_a = ColumnTransformer(
        transformers=[("num_stock", StandardScaler(), feats_a)],
        remainder="drop",
    )

    # Skenario B: 4 fitur kondisi stok + log1p(nilai_persediaan) -> StandardScaler
    feats_b_linear = ["jumlah_stok", "batas_minimum", "selisih_stok", "rasio_stok_minimum"]
    feats_b_skewed = ["nilai_persediaan"]
    skew_pipe = Pipeline(
        steps=[
            ("log1p", FunctionTransformer(np.log1p, validate=True)),
            ("scaler", StandardScaler()),
        ]
    )
    prep_b = ColumnTransformer(
        transformers=[
            ("num_stock", StandardScaler(), feats_b_linear),
            ("num_value_log", skew_pipe, feats_b_skewed),
        ],
        remainder="drop",
    )
    return feats_a, prep_a, feats_b_linear + ["log1p_nilai_persediaan"], prep_b


def assign_deterministic_cluster_labels(df: pd.DataFrame, raw_labels: np.ndarray) -> pd.DataFrame:
    """
    Pelabelan interpretatif pasca-clustering (Post-Clustering Business Labeling):
    Mengurutkan cluster secara deterministik berdasarkan rata-rata rasio_stok_minimum
    agar nama profil selalu konsisten meski urutan ID acak K-Means berubah antar run.
    """
    tmp = df.copy()
    tmp["cluster_id_raw"] = raw_labels

    centroid_order = (
        tmp.groupby("cluster_id_raw")[["rasio_stok_minimum", "selisih_stok"]]
        .mean()
        .sort_values(["rasio_stok_minimum", "selisih_stok"], ascending=True)
        .index.tolist()
    )

    business_profiles = [
        (0, "Stok Kritis / Defisit Dalam", "Stok habis atau jauh di bawah batas minimum; prioritas pemeriksaan restock."),
        (1, "Stok Menipis / Mendekati Minimum", "Stok berada di sekitar atau sedikit di bawah batas minimum; masuk daftar restock."),
        (2, "Stok Sehat / Operasional Optimal", "Stok berada pada rentang aman di atas batas minimum."),
        (3, "Stok Berlebih / Indikasi Overstock", "Stok jauh melampaui batas minimum (rasio tinggi); tunda pembelian ulang."),
    ]

    id_map = {}
    label_map = {}
    desc_map = {}
    for rank, raw_cid in enumerate(centroid_order):
        norm_id, lbl, desc = business_profiles[min(rank, len(business_profiles) - 1)]
        id_map[raw_cid] = norm_id
        label_map[raw_cid] = lbl
        desc_map[raw_cid] = desc

    tmp["cluster_id"] = tmp["cluster_id_raw"].map(id_map)
    tmp["cluster_label"] = tmp["cluster_id_raw"].map(label_map)
    tmp["cluster_description"] = tmp["cluster_id_raw"].map(desc_map)
    return tmp.drop(columns=["cluster_id_raw"])


def run_feature_engineering():
    print("=" * 78)
    print("TAHAP 10: FEATURE ENGINEERING, TRANSFORMASI, & PELABELAN CLUSTER")
    print("=" * 78)

    master = pd.read_csv(MASTER_PATH)
    df = engineer_features(master)

    # 1. Bukti efektivitas transformasi log1p pada fitur skewed
    skew_before = float(df["nilai_persediaan"].skew())
    skew_after = float(df["log1p_nilai_persediaan"].skew())
    print(f"\n[1] Populasi model          : {len(df)} SKU fisik (4 produk non_fisik dikecualikan)")
    print(f"[2] Skewness nilai_persediaan sebelum log1p : {skew_before:.3f}")
    print(f"[2] Skewness nilai_persediaan sesudah log1p : {skew_after:.3f}")

    # 2. Fit & transform kedua skenario preprocessing
    feats_a, prep_a, cols_b, prep_b = build_preprocessors()
    X_a = prep_a.fit_transform(df)
    X_b = prep_b.fit_transform(df)

    scaled_a_df = pd.DataFrame(X_a, columns=[f"z_{c}" for c in feats_a])
    scaled_a_df.insert(0, "product_id", df["product_id"].values)

    scaled_b_df = pd.DataFrame(X_b, columns=[f"z_{c}" for c in cols_b])
    scaled_b_df.insert(0, "product_id", df["product_id"].values)

    # Verifikasi sifat StandardScaler (mean ~ 0, std ~ 1)
    print("\n[3] Verifikasi Penskalaan StandardScaler (Skenario A):")
    stats_a = pd.DataFrame(
        {
            "mean_scaled": np.round(X_a.mean(axis=0), 4),
            "std_scaled": np.round(X_a.std(axis=0), 4),
        },
        index=feats_a,
    )
    print(stats_a.to_string())

    # 3. Demonstrasi pelabelan interpretatif pasca-clustering (KMeans k=4 pada Skenario A)
    km4 = KMeans(n_clusters=4, random_state=42, n_init=20)
    raw_labels = km4.fit_predict(X_a)
    sil = silhouette_score(X_a, raw_labels)
    dbi = davies_bouldin_score(X_a, raw_labels)
    labeled_df = assign_deterministic_cluster_labels(df, raw_labels)

    print(f"\n[4] Evaluasi Cepat KMeans (k=4, Skenario A): Silhouette = {sil:.4f} | Davies-Bouldin = {dbi:.4f}")
    print("\n[5] Profil Centroid & Pelabelan Interpretatif Cluster:")
    prof = (
        labeled_df.groupby(["cluster_id", "cluster_label"])[
            ["jumlah_stok", "batas_minimum", "selisih_stok", "rasio_stok_minimum", "nilai_persediaan"]
        ]
        .agg(["count", "mean"])
        .round(2)
    )
    print(prof.to_string())

    # 4. Simpan seluruh artefak siap pakai untuk AE-1 & FastAPI
    df.to_csv(ARTIFACT_DIR / "features_engineered_raw.csv", index=False)
    scaled_a_df.to_csv(ARTIFACT_DIR / "features_scaled_scenario_a.csv", index=False)
    scaled_b_df.to_csv(ARTIFACT_DIR / "features_scaled_scenario_b.csv", index=False)
    labeled_df.to_csv(ARTIFACT_DIR / "labeled_inventory_clusters.csv", index=False)
    joblib.dump(prep_a, ARTIFACT_DIR / "preprocessor_scenario_a.joblib")
    joblib.dump(prep_b, ARTIFACT_DIR / "preprocessor_scenario_b.joblib")

    print(f"\nSeluruh artefak fitur, preprocessor (.joblib), & hasil pelabelan tersimpan di: {ARTIFACT_DIR}")


if __name__ == "__main__":
    run_feature_engineering()
