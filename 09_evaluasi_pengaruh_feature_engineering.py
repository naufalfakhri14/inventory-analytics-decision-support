"""
Tahap 14 Checklist Tech-Stack ASAH: Eksperimen Ablasi & Evaluasi Pengaruh Feature Engineering
Capstone Project Asah 2026 - Tim A26-CS153 (Warung Sembako Mbak Hesti)

Mengukur secara kuantitatif pengaruh setiap tahapan feature engineering & transformasi
terhadap kinerja model clustering (K-Means k=4 & Agglomerative Ward k=4) pada split 80/20 yang sama
dan bebas data leakage:
  - Exp-1  : Baseline Mentah          -> [jumlah_stok, batas_minimum]
  - Exp-2  : + Selisih Stok           -> [jumlah_stok, batas_minimum, selisih_stok]
  - Exp-3  : + Rasio Stok (Skenario A)-> [jumlah_stok, batas_minimum, selisih_stok, rasio_stok_minimum]
  - Exp-4A : + Nilai Persediaan (Raw) -> Exp-3 + [nilai_persediaan] (tanpa log1p)
  - Exp-4B : + Nilai Persediaan (Log) -> Exp-3 + [log1p(nilai_persediaan)] (Skenario B)
  - Exp-5  : + One-Hot 10 Kategori    -> Exp-3 + OneHotEncoder(kategori)

Output:
  - Ringkasan tabel perbandingan + delta (Δ) terhadap Baseline di terminal
  - ./artifacts_model/feature_engineering_impact_report.csv

Cara menjalankan:
    python -m pip install pandas numpy scikit-learn
    python 09_evaluasi_pengaruh_feature_engineering.py
"""

from pathlib import Path
import numpy as np
import pandas as pd

try:
    from sklearn.model_selection import train_test_split
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, FunctionTransformer, OneHotEncoder
    from sklearn.cluster import KMeans, AgglomerativeClustering
    from sklearn.neighbors import NearestCentroid
    from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
except ImportError as exc:
    raise SystemExit(
        f"Library belum terinstal ({exc}). Jalankan dulu:\n"
        "    python -m pip install pandas numpy scikit-learn"
    ) from exc

BASE_DIR = Path(__file__).resolve().parent
MASTER_PATH = BASE_DIR / "master_produk_persediaan.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts_model"
ARTIFACT_DIR.mkdir(exist_ok=True)

K_CLUSTERS = 4
SEEDS = [42, 7, 123, 2026]


def build_experiments():
    base_2 = ["jumlah_stok", "batas_minimum"]
    base_3 = ["jumlah_stok", "batas_minimum", "selisih_stok"]
    base_4 = ["jumlah_stok", "batas_minimum", "selisih_stok", "rasio_stok_minimum"]

    log_pipe = Pipeline(
        steps=[
            ("log1p", FunctionTransformer(np.log1p, validate=True)),
            ("scaler", StandardScaler()),
        ]
    )

    return [
        (
            "Exp-1: Baseline Mentah (2 fitur)",
            ColumnTransformer([("num", StandardScaler(), base_2)], remainder="drop"),
        ),
        (
            "Exp-2: + selisih_stok (3 fitur)",
            ColumnTransformer([("num", StandardScaler(), base_3)], remainder="drop"),
        ),
        (
            "Exp-3: + rasio_stok_minimum [Skenario A] (4 fitur)",
            ColumnTransformer([("num", StandardScaler(), base_4)], remainder="drop"),
        ),
        (
            "Exp-4A: + nilai_persediaan RAW tanpa log1p (5 fitur)",
            ColumnTransformer([("num", StandardScaler(), base_4 + ["nilai_persediaan"])], remainder="drop"),
        ),
        (
            "Exp-4B: + log1p(nilai_persediaan) [Skenario B] (5 fitur)",
            ColumnTransformer(
                [
                    ("num", StandardScaler(), base_4),
                    ("log_val", log_pipe, ["nilai_persediaan"]),
                ],
                remainder="drop",
            ),
        ),
        (
            "Exp-5: Skenario A + OneHot Kategori (14 fitur)",
            ColumnTransformer(
                [
                    ("num", StandardScaler(), base_4),
                    ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["kategori"]),
                ],
                remainder="drop",
            ),
        ),
    ]


def evaluate_ablation():
    master = pd.read_csv(MASTER_PATH)
    fisik = master[master["jenis_pengelolaan"] == "fisik"].copy().reset_index(drop=True)

    # Split 80/20 identik dengan Tahap 12 & 13 agar perbandingan 100% adil
    train_df, test_df = train_test_split(
        fisik, test_size=0.20, random_state=42, stratify=fisik["status_stok"]
    )

    rows = []
    for exp_name, preprocessor in build_experiments():
        # Fit preprocessor HANYA pada train_df (anti data leakage)
        X_tr = preprocessor.fit_transform(train_df)
        X_te = preprocessor.transform(test_df)

        # --- K-Means k=4 ---
        km = KMeans(n_clusters=K_CLUSTERS, random_state=42, n_init=20)
        tr_km = km.fit_predict(X_tr)
        te_km = km.predict(X_te)
        ari_km = np.mean(
            [
                adjusted_rand_score(tr_km, KMeans(n_clusters=K_CLUSTERS, random_state=s, n_init=20).fit_predict(X_tr))
                for s in SEEDS[1:]
            ]
        )

        # --- Agglomerative Ward k=4 + NearestCentroid ---
        agg = AgglomerativeClustering(n_clusters=K_CLUSTERS, linkage="ward")
        tr_agg = agg.fit_predict(X_tr)
        nc = NearestCentroid().fit(X_tr, tr_agg)
        te_agg = nc.predict(X_te)

        rows.append(
            {
                "Eksperimen": exp_name,
                "Dimensi": X_tr.shape[1],
                "KM_Train_Sil": round(silhouette_score(X_tr, tr_km), 4),
                "KM_Test_Sil": round(silhouette_score(X_te, te_km), 4),
                "KM_Train_DBI": round(davies_bouldin_score(X_tr, tr_km), 4),
                "KM_Test_DBI": round(davies_bouldin_score(X_te, te_km), 4),
                "KM_Seed_ARI": round(float(ari_km), 4),
                "AGG_Train_Sil": round(silhouette_score(X_tr, tr_agg), 4),
                "AGG_Test_Sil": round(silhouette_score(X_te, te_agg), 4),
                "AGG_Test_DBI": round(davies_bouldin_score(X_te, te_agg), 4),
            }
        )

    res_df = pd.DataFrame(rows)

    # Hitung perubahan (Delta) relatif terhadap Exp-1 Baseline untuk KMeans Test Silhouette & Test DBI
    base_sil = res_df.loc[0, "KM_Test_Sil"]
    base_dbi = res_df.loc[0, "KM_Test_DBI"]
    res_df["Delta_KM_Test_Sil"] = (res_df["KM_Test_Sil"] - base_sil).round(4)
    res_df["Delta_KM_Test_DBI"] = (res_df["KM_Test_DBI"] - base_dbi).round(4)

    out_csv = ARTIFACT_DIR / "feature_engineering_impact_report.csv"
    res_df.to_csv(out_csv, index=False)

    print("=" * 108)
    print("EVALUASI PENGARUH FEATURE ENGINEERING & TRANSFORMASI (K=4, SPLIT 80/20 BEBAS LEAKAGE)")
    print("=" * 108)
    print(res_df.to_string(index=False))

    print("\n" + "-" * 108)
    print("PANDUAN MEMBACA HASIL ABLASI:")
    print("  • Delta_KM_Test_Sil > 0 : Feature engineering MENINGKATKAN kualitas pemisahan cluster pada data uji.")
    print("  • Delta_KM_Test_DBI < 0 : Feature engineering MENURUNKAN tumpang-tindih antar-cluster (lebih baik).")
    print("  • Bandingkan Exp-4A vs Exp-4B untuk melihat efek transformasi log1p pada nilai_persediaan skewed.")
    print("  • Bandingkan Exp-3 vs Exp-5 untuk melihat dampak dimensi biner sparse (One-Hot 10 kategori).")
    print(f"\nLaporan ablasi tersimpan di: {out_csv}")


if __name__ == "__main__":
    evaluate_ablation()
