"""
Tahap 13 Checklist Tech-Stack ASAH: Pengembangan, Perbandingan, & Evaluasi Model Clustering
Capstone Project Asah 2026 - Tim A26-CS153 (Warung Sembako Mbak Hesti)

Sesuai Project Plan Hal. 9-10, 14, & 45-47:
- Model yang sesuai kebutuhan fitur: Unsupervised Learning (Clustering Profil Persediaan).
- Forecasting / Regression / Classification risiko kehabisan stok TIDAK dibuat karena tidak tersedia
  data transaksi POS historis maupun ground-truth kejadian kehabisan stok aktual.
- Membandingkan 3 algoritma pada dataset & preprocessing yang sama (80/20 stratified split, bebas leakage):
  1. K-Means Clustering (k = 2..6)
  2. Agglomerative Clustering Ward + NearestCentroid (k = 2..6)
  3. Gaussian Mixture Model / GMM (k = 2..6)
- Metrik evaluasi: Silhouette Score, Davies-Bouldin Index (Train & Test), Calinski-Harabasz,
  keseimbangan ukuran cluster, dan stabilitas random seed (ARI).

Cara menjalankan:
    python -m pip install pandas numpy scikit-learn joblib
    python 08_pengembangan_dan_evaluasi_model.py
"""

from pathlib import Path
from datetime import date
import json
import numpy as np
import pandas as pd

try:
    import joblib
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans, AgglomerativeClustering
    from sklearn.mixture import GaussianMixture
    from sklearn.neighbors import NearestCentroid
    from sklearn.metrics import (
        silhouette_score,
        davies_bouldin_score,
        calinski_harabasz_score,
        adjusted_rand_score,
    )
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
SEEDS = [42, 7, 123, 2026]


def build_deterministic_label_map(X_train_df: pd.DataFrame, raw_labels: np.ndarray) -> dict:
    """Memetakan raw cluster ID -> (normalized_id, label_bisnis, deskripsi) secara deterministik."""
    tmp = X_train_df.copy()
    tmp["raw_cid"] = raw_labels
    ordered = (
        tmp.groupby("raw_cid")[["rasio_stok_minimum", "selisih_stok"]]
        .mean()
        .sort_values(["rasio_stok_minimum", "selisih_stok"], ascending=True)
        .index.tolist()
    )
    profiles = [
        (0, "Stok Kritis / Defisit Dalam", "Stok habis atau jauh di bawah batas minimum; prioritas pemeriksaan restock."),
        (1, "Stok Menipis / Mendekati Minimum", "Stok berada di sekitar atau sedikit di bawah batas minimum; masuk daftar restock."),
        (2, "Stok Sehat / Operasional Optimal", "Stok berada pada rentang aman di atas batas minimum."),
        (3, "Stok Berlebih / Indikasi Overstock", "Stok jauh melampaui batas minimum (rasio tinggi); tunda pembelian ulang."),
    ]
    mapping = {}
    for rank, raw_cid in enumerate(ordered):
        nid, lbl, desc = profiles[min(rank, len(profiles) - 1)]
        mapping[int(raw_cid)] = {
            "cluster_id": nid,
            "cluster_label": lbl,
            "cluster_description": desc,
        }
    return mapping


def train_and_compare_models():
    master = pd.read_csv(MASTER_PATH)
    fisik = master[master["jenis_pengelolaan"] == "fisik"].copy().reset_index(drop=True)

    train_df, test_df = train_test_split(
        fisik, test_size=0.20, random_state=42, stratify=fisik["status_stok"]
    )
    X_train = train_df[FEATURE_COLS].reset_index(drop=True)
    X_test = test_df[FEATURE_COLS].reset_index(drop=True)

    # Fit StandardScaler HANYA pada X_train (anti data leakage)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    records = []
    for k in range(2, 7):
        # 1. K-Means
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        tr_km = km.fit_predict(X_train_s)
        te_km = km.predict(X_test_s)
        ari_km = np.mean(
            [
                adjusted_rand_score(tr_km, KMeans(n_clusters=k, random_state=s, n_init=20).fit_predict(X_train_s))
                for s in SEEDS[1:]
            ]
        )
        min_sz_km = int(pd.Series(tr_km).value_counts().min())
        records.append(
            {
                "Algoritma": "KMeans",
                "k": k,
                "Train_Silhouette": round(silhouette_score(X_train_s, tr_km), 4),
                "Test_Silhouette": round(silhouette_score(X_test_s, te_km), 4),
                "Train_DBI": round(davies_bouldin_score(X_train_s, tr_km), 4),
                "Test_DBI": round(davies_bouldin_score(X_test_s, te_km), 4),
                "Train_CH": round(calinski_harabasz_score(X_train_s, tr_km), 2),
                "Min_Cluster_Size": min_sz_km,
                "Seed_Stability_ARI": round(float(ari_km), 4),
            }
        )

        # 2. Agglomerative (Ward) + NearestCentroid untuk prediksi Test
        agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
        tr_agg = agg.fit_predict(X_train_s)
        nc = NearestCentroid().fit(X_train_s, tr_agg)
        te_agg = nc.predict(X_test_s)
        min_sz_agg = int(pd.Series(tr_agg).value_counts().min())
        records.append(
            {
                "Algoritma": "Agglomerative (Ward)",
                "k": k,
                "Train_Silhouette": round(silhouette_score(X_train_s, tr_agg), 4),
                "Test_Silhouette": round(silhouette_score(X_test_s, te_agg), 4),
                "Train_DBI": round(davies_bouldin_score(X_train_s, tr_agg), 4),
                "Test_DBI": round(davies_bouldin_score(X_test_s, te_agg), 4),
                "Train_CH": round(calinski_harabasz_score(X_train_s, tr_agg), 2),
                "Min_Cluster_Size": min_sz_agg,
                "Seed_Stability_ARI": 1.0000,  # Deterministik tanpa random seed
            }
        )

        # 3. Gaussian Mixture Model (GMM)
        gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=42, n_init=10)
        tr_gmm = gmm.fit_predict(X_train_s)
        te_gmm = gmm.predict(X_test_s)
        ari_gmm = np.mean(
            [
                adjusted_rand_score(
                    tr_gmm,
                    GaussianMixture(n_components=k, covariance_type="full", random_state=s, n_init=10).fit_predict(X_train_s),
                )
                for s in SEEDS[1:]
            ]
        )
        min_sz_gmm = int(pd.Series(tr_gmm).value_counts().min())
        records.append(
            {
                "Algoritma": "GaussianMixture (GMM)",
                "k": k,
                "Train_Silhouette": round(silhouette_score(X_train_s, tr_gmm), 4),
                "Test_Silhouette": round(silhouette_score(X_test_s, te_gmm), 4),
                "Train_DBI": round(davies_bouldin_score(X_train_s, tr_gmm), 4),
                "Test_DBI": round(davies_bouldin_score(X_test_s, te_gmm), 4),
                "Train_CH": round(calinski_harabasz_score(X_train_s, tr_gmm), 2),
                "Min_Cluster_Size": min_sz_gmm,
                "Seed_Stability_ARI": round(float(ari_gmm), 4),
            }
        )

    comp_df = pd.DataFrame(records).sort_values(["Test_Silhouette", "Train_Silhouette"], ascending=False)
    comp_df.to_csv(ARTIFACT_DIR / "model_comparison_report.csv", index=False)

    print("=" * 94)
    print("PERBANDINGAN 3 ALGORITMA CLUSTERING (K-MEANS, AGGLOMERATIVE, GMM) — TRAIN VS TEST")
    print("=" * 94)
    print(comp_df.to_string(index=False))

    # =========================================================================
    # FINALISASI MODEL TERPILIH: K-MEANS (k=4) DALAM PIPELINE SIAP SERVING FASTAPI
    # =========================================================================
    final_k = 4
    final_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=final_k, random_state=42, n_init=20)),
        ]
    )
    final_pipeline.fit(X_train)
    raw_train_lbl = final_pipeline.predict(X_train)
    raw_test_lbl = final_pipeline.predict(X_test)
    label_map = build_deterministic_label_map(X_train, raw_train_lbl)

    bundle = {
        "model_version": "kmeans_k4_snapshot_v1",
        "trained_date": str(date.today()),
        "feature_cols": FEATURE_COLS,
        "pipeline": final_pipeline,
        "label_map": label_map,
        "disclaimer": (
            "Hasil clustering merupakan profil karakteristik persediaan berdasarkan data eksperimen sintetis "
            "dan bukan prediksi pasti kehabisan stok."
        ),
    }
    bundle_path = ARTIFACT_DIR / "final_clustering_bundle.joblib"
    joblib.dump(bundle, bundle_path)

    # Ringkasan profil cluster pada data Train & Test
    k4_row = comp_df[(comp_df["Algoritma"] == "KMeans") & (comp_df["k"] == final_k)].iloc[0].to_dict()
    model_card = {
        "model_version": bundle["model_version"],
        "algoritma_terpilih": "K-Means Clustering (k=4) dalam Scikit-learn Pipeline (StandardScaler + KMeans)",
        "alasan_pemilihan": (
            "Menghasilkan pemisahan 4 profil persediaan yang jelas & mudah diinterpretasikan secara bisnis "
            "(Kritis, Menipis, Sehat, Overstock), stabil lintas random seed, menggeneralisasi dengan baik "
            "ke data Test 20%, dan mendukung metode .predict() secara native untuk serving real-time di FastAPI."
        ),
        "fitur_input": FEATURE_COLS,
        "evaluasi_k4": {k: (v.item() if hasattr(v, "item") else v) for k, v in k4_row.items()},
        "profil_label": label_map,
        "keterbatasan": [
            "Dilatih pada data persediaan sintetis terstruktur (100 SKU train, 26 SKU test); bukan kondisi stok aktual rak.",
            "Hanya memotret profil persediaan snapshot (tidak menggunakan data penjualan POS atau lead time pemasok).",
            "Berfungsi sebagai informasi pendukung di aplikasi, tidak menggantikan aturan status stok & daftar restock.",
        ],
    }
    card_path = ARTIFACT_DIR / "model_card.json"
    card_path.write_text(json.dumps(model_card, indent=2, ensure_ascii=False), encoding="utf-8")

    # Demonstrasi inferensi tunggal seperti yang akan dipakai AE-1 di FastAPI
    print("\n" + "=" * 94)
    print("SIMULASI INFERENSI FASTAPI (4 SAMPEL PRODUK BARU)")
    print("=" * 94)
    sample_inputs = [
        {"nama": "Indomie Soto (Habis)", "jumlah_stok": 0, "batas_minimum": 20},
        {"nama": "Gulaku 1 kg (Menipis)", "jumlah_stok": 8, "batas_minimum": 12},
        {"nama": "Mie Sedaap Goreng (Sehat)", "jumlah_stok": 38, "batas_minimum": 20},
        {"nama": "Korek Gas Daiwa (Overstock)", "jumlah_stok": 60, "batas_minimum": 15},
    ]
    for s in sample_inputs:
        selisih = s["jumlah_stok"] - s["batas_minimum"]
        rasio = round(s["jumlah_stok"] / s["batas_minimum"], 4)
        X_in = pd.DataFrame([[s["jumlah_stok"], s["batas_minimum"], selisih, rasio]], columns=FEATURE_COLS)
        raw_c = int(final_pipeline.predict(X_in)[0])
        info = label_map[raw_c]
        print(f"  - {s['nama']:<30} -> Cluster {info['cluster_id']}: {info['cluster_label']}")

    print(f"\nArtefak model final tersimpan:")
    print(f"  - {ARTIFACT_DIR / 'model_comparison_report.csv'}")
    print(f"  - {bundle_path}")
    print(f"  - {card_path}")


if __name__ == "__main__":
    train_and_compare_models()
