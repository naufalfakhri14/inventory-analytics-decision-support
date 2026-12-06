"""
Tahap 5 Checklist Tech-Stack ASAH: Ekspor Artefak Data & Hasil Analisis Siap Pakai untuk Tim (FS & AE)
Capstone Project Asah 2026 - Tim A26-CS153 (Warung Sembako Mbak Hesti)

Input  : master_produk_persediaan.csv, riwayat_pergerakan_stok_sintetis.csv
Output : Folder ./handoff/ berisi seluruh file siap pakai untuk:
         - FS-2 / FS-3 (Backend Express.js & PostgreSQL Neon)
         - FS-1        (Frontend React.js Dashboard & Mock API)
         - AE-1        (Model Clustering Scikit-learn & REST API FastAPI)

Cara menjalankan:
    python 04_export_handoff_tim.py
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MASTER_PATH = BASE_DIR / "master_produk_persediaan.csv"
MOV_PATH = BASE_DIR / "riwayat_pergerakan_stok_sintetis.csv"
HANDOFF_DIR = BASE_DIR / "handoff"
HANDOFF_DIR.mkdir(exist_ok=True)


def write_json(path: Path, payload):
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            default=lambda o: None if pd.isna(o) else (o.item() if hasattr(o, "item") else str(o)),
        ),
        encoding="utf-8",
    )
    print(f"Tersimpan: {path}")


def build_handoff_package():
    master = pd.read_csv(MASTER_PATH)
    mov = pd.read_csv(MOV_PATH)
    mov["tanggal_dt"] = pd.to_datetime(mov["tanggal"])

    fisik = master[master["jenis_pengelolaan"] == "fisik"].copy()
    non_fisik = master[master["jenis_pengelolaan"] == "non_fisik"].copy()

    # =========================================================================
    # 1. SEED DATA UNTUK BACKEND & POSTGRESQL (FS-2 / FS-3)
    # =========================================================================
    seed_products = master[
        [
            "product_id",
            "nama_produk",
            "kategori",
            "satuan",
            "pemasok_referensi",
            "jenis_pengelolaan",
            "harga_beli_satuan_aktual",
            "harga_jual",
            "batas_minimum",
            "jumlah_stok",
            "status_stok",
            "sumber_data_produk",
            "sumber_data_persediaan",
        ]
    ].copy()
    seed_products["is_active"] = True

    seed_csv_path = HANDOFF_DIR / "seed_products_postgres.csv"
    seed_products.to_csv(seed_csv_path, index=False)
    print(f"Tersimpan: {seed_csv_path}")

    # Replace NaN with None for clean JSON null serialization
    seed_records = json.loads(seed_products.to_json(orient="records"))
    write_json(HANDOFF_DIR / "seed_products_postgres.json", seed_records)

    mov_records = json.loads(
        mov.drop(columns=["tanggal_dt"]).to_json(orient="records")
    )
    write_json(HANDOFF_DIR / "seed_stock_movements_postgres.json", mov_records)

    # =========================================================================
    # 2. PAYLOAD ANALISIS TERSTRUKTUR UNTUK DASHBOARD REACT & EXPRESS (FS-1 / FS-2)
    # =========================================================================
    status_counts = fisik["status_stok"].value_counts().reindex(["Normal", "Menipis", "Habis"], fill_value=0)
    total_restock = int(status_counts["Menipis"] + status_counts["Habis"])
    total_nilai = float(fisik["nilai_persediaan"].sum())

    cat_ct = pd.crosstab(fisik["kategori"], fisik["status_stok"]).reindex(
        columns=["Habis", "Menipis", "Normal"], fill_value=0
    )
    cat_ct["total_sku"] = cat_ct.sum(axis=1)
    cat_ct["perlu_restock"] = cat_ct["Habis"] + cat_ct["Menipis"]
    cat_ct["persen_restock"] = (cat_ct["perlu_restock"] / cat_ct["total_sku"] * 100).round(2)
    cat_ct["nilai_persediaan_rp"] = fisik.groupby("kategori")["nilai_persediaan"].sum().round(0).astype(int)
    cat_ct["kontribusi_nilai_persen"] = (cat_ct["nilai_persediaan_rp"] / total_nilai * 100).round(2)
    cat_ct = cat_ct.sort_values("perlu_restock", ascending=False).reset_index()

    restock_df = fisik[fisik["status_stok"].isin(["Habis", "Menipis"])].copy()
    sup_restock = (
        restock_df.groupby("pemasok_referensi")
        .agg(
            jumlah_sku_restock=("product_id", "count"),
            jumlah_habis=("status_stok", lambda s: int((s == "Habis").sum())),
            jumlah_menipis=("status_stok", lambda s: int((s == "Menipis").sum())),
        )
        .sort_values(["jumlah_sku_restock", "jumlah_habis"], ascending=False)
        .reset_index()
    )

    top_defisit = (
        fisik.sort_values(["selisih_stok", "rasio_stok_minimum"])
        .head(10)[
            [
                "product_id",
                "nama_produk",
                "kategori",
                "pemasok_referensi",
                "jumlah_stok",
                "batas_minimum",
                "selisih_stok",
                "rasio_stok_minimum",
                "status_stok",
            ]
        ]
        .to_dict(orient="records")
    )

    dashboard_payload = {
        "meta": {
            "project_team": "A26-CS153",
            "umkm": "Warung Sembako Mbak Hesti",
            "snapshot_date": "2026-11-27",
            "data_source_badge": "Katalog aktual UMKM + data persediaan sintetis terstruktur",
            "disclaimer": "Hasil analisis bersifat informasi pendukung berbasis snapshot, bukan data POS dan bukan prediksi pasti kehabisan stok.",
        },
        "kpi": {
            "total_sku_fisik": int(len(fisik)),
            "total_sku_non_fisik": int(len(non_fisik)),
            "status_normal": int(status_counts["Normal"]),
            "status_menipis": int(status_counts["Menipis"]),
            "status_habis": int(status_counts["Habis"]),
            "total_perlu_restock": total_restock,
            "persen_perlu_restock": round(total_restock / len(fisik) * 100, 2),
            "total_nilai_persediaan_rp": int(round(total_nilai)),
        },
        "by_category": cat_ct.to_dict(orient="records"),
        "restock_by_supplier": sup_restock.to_dict(orient="records"),
        "top_10_deficit": top_defisit,
    }
    write_json(HANDOFF_DIR / "dashboard_analytics_summary.json", dashboard_payload)

    # =========================================================================
    # 3. DATASET SIAP TRAINING & SERVING MODEL CLUSTERING UNTUK AE-1
    # =========================================================================
    cluster_df = fisik[
        [
            "product_id",
            "nama_produk",
            "kategori",
            "jumlah_stok",
            "batas_minimum",
            "selisih_stok",
            "rasio_stok_minimum",
            "harga_beli_satuan_aktual",
            "nilai_persediaan",
            "status_stok",
            "sumber_data_persediaan",
        ]
    ].copy()
    cluster_df["log1p_nilai_persediaan"] = np.round(np.log1p(cluster_df["nilai_persediaan"]), 4)
    assert cluster_df.isna().sum().sum() == 0, "dataset_clustering_ready.csv tidak boleh mengandung NaN!"

    cluster_csv_path = HANDOFF_DIR / "dataset_clustering_ready.csv"
    cluster_df.to_csv(cluster_csv_path, index=False)
    print(f"Tersimpan: {cluster_csv_path}")

    # Contoh payload valid & tidak valid untuk pengujian FastAPI / Postman (Project Plan Hal 47)
    fastapi_samples = {
        "endpoint_rekomendasi": "POST /api/v1/cluster/predict",
        "fitur_skenario_a_minimal": ["jumlah_stok", "batas_minimum", "selisih_stok", "rasio_stok_minimum"],
        "valid_request_single": {
            "product_id": "PRD-016",
            "nama_produk": "Indomie Goreng",
            "jumlah_stok": 4,
            "batas_minimum": 20,
        },
        "valid_request_batch": {
            "items": [
                {"product_id": "PRD-018", "jumlah_stok": 0, "batas_minimum": 20},
                {"product_id": "PRD-003", "jumlah_stok": 8, "batas_minimum": 12},
                {"product_id": "PRD-019", "jumlah_stok": 38, "batas_minimum": 20},
                {"product_id": "PRD-045", "jumlah_stok": 60, "batas_minimum": 15},
            ]
        },
        "expected_response_example": {
            "model_version": "kmeans_k4_snapshot_v1",
            "data_disclaimer": "Profil karakteristik persediaan dari eksperimen data sintetis; bukan prediksi pasti kehabisan stok.",
            "product_id": "PRD-016",
            "computed_features": {
                "selisih_stok": -16,
                "rasio_stok_minimum": 0.2,
            },
            "cluster_id": 0,
            "cluster_label": "Stok Kritis / Defisit Dalam",
            "cluster_description": "Stok sangat rendah atau habis dibandingkan batas minimum; direkomendasikan prioritas pemeriksaan daftar restock.",
        },
        "invalid_requests_for_422_testing": [
            {"kasus": "Stok negatif", "payload": {"product_id": "PRD-016", "jumlah_stok": -5, "batas_minimum": 20}},
            {"kasus": "Batas minimum nol", "payload": {"product_id": "PRD-016", "jumlah_stok": 10, "batas_minimum": 0}},
            {"kasus": "Field wajib kosong", "payload": {"product_id": "PRD-016"}},
            {"kasus": "Tipe data salah", "payload": {"product_id": "PRD-016", "jumlah_stok": "sepuluh", "batas_minimum": 20}},
        ],
    }
    write_json(HANDOFF_DIR / "fastapi_clustering_sample_request.json", fastapi_samples)
    print("\nSELURUH PAKET HANDOFF TIM (FS-1, FS-2, FS-3, & AE-1) BERHASIL DIBUAT!")


if __name__ == "__main__":
    build_handoff_package()
