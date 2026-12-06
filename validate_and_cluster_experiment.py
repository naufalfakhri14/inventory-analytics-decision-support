"""
Validasi Kualitas Dataset Snapshot & Benchmark Eksperimen Clustering
Capstone Project Asah 2026 - Tim A26-CS153 (Warung Sembako Mbak Hesti)

Pendekatan: Opsi 1 (Snapshot Persediaan Jujur - Tanpa Proksi Sales Velocity)
Cara menjalankan:
    pip install pandas numpy scipy scikit-learn
    python validate_and_cluster_experiment.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "raw_katalog_umkm_aktual.csv"
MASTER_PATH = BASE_DIR / "master_produk_persediaan.csv"
MOV_PATH = BASE_DIR / "riwayat_pergerakan_stok_sintetis.csv"


def validate_datasets():
    print("=" * 74)
    print("1. VALIDASI INTEGRITAS, ATURAN BISNIS, & REKONSILIASI DATASET")
    print("=" * 74)

    raw_df = pd.read_csv(RAW_PATH)
    master_df = pd.read_csv(MASTER_PATH)
    mov_df = pd.read_csv(MOV_PATH)

    print(f"[RAW]    Baris: {len(raw_df):>4} | Kolom: {raw_df.shape[1]}")
    print(f"[MASTER] Baris: {len(master_df):>4} | Kolom: {master_df.shape[1]}")
    print(f"[MOV]    Baris: {len(mov_df):>4} | Kolom: {mov_df.shape[1]}")

    assert "kelas_perputaran_abc" not in master_df.columns, (
        "Kolom proksi kelas_perputaran_abc seharusnya sudah dihapus!"
    )
    assert master_df["product_id"].is_unique, "product_id tidak unik!"
    assert mov_df["movement_id"].is_unique, "movement_id tidak unik!"

    fisik = master_df[master_df["jenis_pengelolaan"] == "fisik"].copy()
    non_fisik = master_df[master_df["jenis_pengelolaan"] == "non_fisik"].copy()

    # Validasi nilai numerik dasar
    assert (fisik["jumlah_stok"] >= 0).all(), "Ada stok fisik negatif!"
    assert (fisik["batas_minimum"] > 0).all(), "Ada batas minimum <= 0!"
    assert (fisik["harga_jual"] > fisik["harga_beli_satuan_aktual"]).all(), (
        "Ada harga jual <= harga beli!"
    )

    # Validasi seluruh kolom turunan snapshot
    assert (fisik["selisih_stok"] == (fisik["jumlah_stok"] - fisik["batas_minimum"])).all(), (
        "selisih_stok tidak konsisten!"
    )
    assert np.allclose(
        fisik["rasio_stok_minimum"],
        np.round(fisik["jumlah_stok"] / fisik["batas_minimum"], 2),
        atol=1e-2,
    ), "rasio_stok_minimum tidak konsisten!"

    assert (fisik["margin_rp"] == (fisik["harga_jual"] - fisik["harga_beli_satuan_aktual"])).all(), (
        "margin_rp tidak konsisten!"
    )
    assert np.allclose(
        fisik["margin_persen"],
        np.round(fisik["margin_rp"] / fisik["harga_beli_satuan_aktual"] * 100, 2),
        atol=1e-2,
    ), "margin_persen tidak konsisten!"

    assert (
        fisik["nilai_persediaan"] == (fisik["jumlah_stok"] * fisik["harga_beli_satuan_aktual"])
    ).all(), "nilai_persediaan tidak konsisten!"

    # Validasi aturan status_stok Project Plan
    def expected_status(row):
        if row["jumlah_stok"] == 0:
            return "Habis"
        if row["jumlah_stok"] <= row["batas_minimum"]:
            return "Menipis"
        return "Normal"

    assert (fisik.apply(expected_status, axis=1) == fisik["status_stok"]).all(), (
        "status_stok melanggar aturan Project Plan!"
    )
    assert (non_fisik["status_stok"] == "Non-Fisik").all(), (
        "Produk non_fisik harus berstatus Non-Fisik!"
    )

    # Validasi aritmetika & RBAC pada riwayat pergerakan stok
    for idx, r in mov_df.iterrows():
        if r["jenis_pergerakan"] == "barang_masuk":
            assert r["stok_sesudah"] == r["stok_sebelum"] + r["jumlah"], f"Error baris {idx}"
        elif r["jenis_pergerakan"] == "barang_keluar":
            assert r["stok_sesudah"] == r["stok_sebelum"] - r["jumlah"], f"Error baris {idx}"
            assert r["stok_sesudah"] >= 0, f"Stok negatif pada baris {idx}"
        elif r["jenis_pergerakan"] == "penyesuaian_stok":
            assert r["stok_sesudah"] == r["stok_sebelum"] + r["jumlah"], f"Error baris {idx}"
            assert r["peran_pengguna"] == "Pemilik Warung", (
                f"RBAC violation pada {r['movement_id']}: penyesuaian oleh {r['peran_pengguna']}"
            )

    # Rekonsiliasi saldo akhir riwayat dengan snapshot master_produk_persediaan.csv
    mov_sorted = mov_df.sort_values(["tanggal", "waktu", "movement_id"])
    last_bal = mov_sorted.groupby("product_id")["stok_sesudah"].last()
    master_bal = fisik.set_index("product_id")["jumlah_stok"]
    for pid, bal in last_bal.items():
        assert master_bal.loc[pid] == bal, (
            f"Saldo akhir {pid} di riwayat ({bal}) != master ({master_bal.loc[pid]})"
        )

    print("SEMUA ASSERTION INTEGRITAS, MARGIN, NILAI PERSEDIAAN, RBAC, & REKONSILIASI: LULUS 100%!")
    return raw_df, fisik, non_fisik, mov_df


def analyze_statistics(fisik: pd.DataFrame):
    print("\n" + "=" * 74)
    print("2. ANALISIS DESKRIPTIF SNAPSHOT PERSEDIAAN")
    print("=" * 74)

    print("\nDistribusi Status Stok (126 SKU Fisik):")
    print(fisik["status_stok"].value_counts().to_string())

    print("\nRingkasan Nilai Persediaan (Rp) & Margin (%) per Kategori:")
    summary = (
        fisik.groupby("kategori")
        .agg(
            jumlah_sku=("product_id", "count"),
            perlu_restock=("status_stok", lambda s: s.isin(["Habis", "Menipis"]).sum()),
            total_nilai_persediaan=("nilai_persediaan", "sum"),
            rata_rasio_stok=("rasio_stok_minimum", "mean"),
            median_margin_pct=("margin_persen", "median"),
        )
        .round(2)
        .sort_values("total_nilai_persediaan", ascending=False)
    )
    print(summary.to_string())
    print(f"\nTotal Nilai Persediaan Fisik (Snapshot): Rp {fisik['nilai_persediaan'].sum():,.0f}")

    # Distribusi right-skewed harga & nilai persediaan (tipikal ritel)
    print(f"Skewness Harga Beli Aktual : {stats.skew(fisik['harga_beli_satuan_aktual']):.3f}")
    print(f"Skewness Nilai Persediaan  : {stats.skew(fisik['nilai_persediaan']):.3f}")


def run_clustering_scenario(fisik: pd.DataFrame, name: str, feature_cols: list[str]):
    print("\n" + "-" * 74)
    print(f"SKENARIO CLUSTERING: {name}")
    print(f"Fitur: {feature_cols}")
    print("-" * 74)

    X = fisik[feature_cols].copy()
    X_scaled = StandardScaler().fit_transform(X)

    results = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        lbl_km = km.fit_predict(X_scaled)
        results.append(
            {
                "Algoritma": "KMeans",
                "k": k,
                "Silhouette": round(silhouette_score(X_scaled, lbl_km), 4),
                "Davies_Bouldin": round(davies_bouldin_score(X_scaled, lbl_km), 4),
            }
        )

        agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
        lbl_agg = agg.fit_predict(X_scaled)
        results.append(
            {
                "Algoritma": "Agglomerative (Ward)",
                "k": k,
                "Silhouette": round(silhouette_score(X_scaled, lbl_agg), 4),
                "Davies_Bouldin": round(davies_bouldin_score(X_scaled, lbl_agg), 4),
            }
        )

    res_df = pd.DataFrame(results).sort_values("Silhouette", ascending=False)
    print(res_df.to_string(index=False))

    # Cek stabilitas KMeans k=4 antar seed
    seeds = [42, 7, 123, 2026]
    base = KMeans(n_clusters=4, random_state=seeds[0], n_init=20).fit_predict(X_scaled)
    aris = [
        adjusted_rand_score(
            base, KMeans(n_clusters=4, random_state=s, n_init=20).fit_predict(X_scaled)
        )
        for s in seeds[1:]
    ]
    print(f"\nStabilitas KMeans (k=4) lintas random seed (ARI rata-rata): {np.mean(aris):.4f}")

    df_prof = fisik.copy()
    df_prof["cluster_k4"] = base
    show_cols = ["jumlah_stok", "batas_minimum", "selisih_stok", "rasio_stok_minimum", "nilai_persediaan"]
    print("\nProfil Rata-Rata per Cluster (KMeans k=4):")
    print(df_prof.groupby("cluster_k4")[show_cols].agg(["count", "mean"]).round(2).to_string())


if __name__ == "__main__":
    _, fisik_df, _, _ = validate_datasets()
    analyze_statistics(fisik_df)

    # Skenario A: Fitur Kondisi Stok Murni (paling ringan & langsung cocok kontrak FastAPI)
    run_clustering_scenario(
        fisik_df,
        "A - Profil Kondisi Stok Murni",
        ["jumlah_stok", "batas_minimum", "selisih_stok", "rasio_stok_minimum"],
    )

    # Skenario B: Fitur Kondisi Stok + Nilai Persediaan (log1p untuk meredam skewness Rupiah)
    fisik_df["log1p_nilai_persediaan"] = np.log1p(fisik_df["nilai_persediaan"])
    run_clustering_scenario(
        fisik_df,
        "B - Profil Kondisi & Nilai Persediaan",
        ["jumlah_stok", "batas_minimum", "selisih_stok", "rasio_stok_minimum", "log1p_nilai_persediaan"],
    )
