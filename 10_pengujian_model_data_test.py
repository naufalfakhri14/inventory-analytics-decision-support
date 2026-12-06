"""
Tahap 15 Checklist Tech-Stack ASAH: Pengujian Model pada Data yang Tidak Digunakan untuk Training
Capstone Project Asah 2026 - Tim A26-CS153 (Warung Sembako Mbak Hesti)

Prasyarat:
    Jalankan terlebih dahulu:
      1. python 07_train_test_split_dan_anti_leakage.py
      2. python 08_pengembangan_dan_evaluasi_model.py

Pengujian yang dilakukan (100% pada data di luar training):
  1. Hold-Out Test Set (20% = 26 SKU fisik): Silhouette Score, Davies-Bouldin Index,
     Calinski-Harabasz Index, Silhouette per cluster, & audit kesesuaian bisnis.
  2. Stress Test & Edge-Case Unseen Inputs (6 skenario operasional baru di luar dataset).
  3. Uji Penolakan Input Tidak Valid (guardrail konsisten dengan validasi FastAPI HTTP 422).

Output:
  - ./artifacts_model/test_predictions_detail.csv
  - ./artifacts_model/test_evaluation_summary.json

Cara menjalankan:
    python 10_pengujian_model_data_test.py
"""

from pathlib import Path
from datetime import date
import json
import numpy as np
import pandas as pd

try:
    import joblib
    from sklearn.metrics import (
        silhouette_score,
        silhouette_samples,
        davies_bouldin_score,
        calinski_harabasz_score,
    )
except ImportError as exc:
    raise SystemExit(
        f"Library belum terinstal ({exc}). Jalankan dulu:\n"
        "    python -m pip install pandas numpy scikit-learn joblib"
    ) from exc

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts_model"
TRAIN_PATH = ARTIFACT_DIR / "train_clustering_80pct.csv"
TEST_PATH = ARTIFACT_DIR / "test_clustering_20pct.csv"
BUNDLE_PATH = ARTIFACT_DIR / "final_clustering_bundle.joblib"


def predict_single_safe(bundle: dict, jumlah_stok, batas_minimum) -> dict:
    """Fungsi inferensi dengan validasi ketat (siap dipakai langsung di FastAPI AE-1)."""
    if not isinstance(jumlah_stok, (int, float, np.integer, np.floating)) or isinstance(jumlah_stok, bool):
        raise ValueError("jumlah_stok harus berupa angka.")
    if not isinstance(batas_minimum, (int, float, np.integer, np.floating)) or isinstance(batas_minimum, bool):
        raise ValueError("batas_minimum harus berupa angka.")
    if pd.isna(jumlah_stok) or pd.isna(batas_minimum):
        raise ValueError("jumlah_stok dan batas_minimum tidak boleh kosong/NaN.")
    if jumlah_stok < 0:
        raise ValueError("jumlah_stok tidak boleh negatif.")
    if batas_minimum <= 0:
        raise ValueError("batas_minimum harus lebih besar dari 0.")

    selisih = float(jumlah_stok) - float(batas_minimum)
    rasio = round(float(jumlah_stok) / float(batas_minimum), 4)
    cols = bundle["feature_cols"]
    X_in = pd.DataFrame([[jumlah_stok, batas_minimum, selisih, rasio]], columns=cols)

    raw_cid = int(bundle["pipeline"].predict(X_in)[0])
    profile = bundle["label_map"][raw_cid]
    return {
        "computed_features": {"selisih_stok": selisih, "rasio_stok_minimum": rasio},
        "cluster_id": profile["cluster_id"],
        "cluster_label": profile["cluster_label"],
        "cluster_description": profile["cluster_description"],
    }


def run_unseen_model_testing():
    for path in (TRAIN_PATH, TEST_PATH, BUNDLE_PATH):
        if not path.exists():
            raise FileNotFoundError(
                f"File tidak ditemukan: {path.name}. Jalankan 07_train_test_split_dan_anti_leakage.py "
                "dan 08_pengembangan_dan_evaluasi_model.py terlebih dahulu."
            )

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    bundle = joblib.load(BUNDLE_PATH)

    # -------------------------------------------------------------------------
    # VERIFIKASI 0 KEBOCORAN ANTARA TRAIN & TEST
    # -------------------------------------------------------------------------
    overlap = set(train_df["product_id"]).intersection(set(test_df["product_id"]))
    assert len(overlap) == 0, f"Ditemukan kebocoran ID antara Train dan Test: {overlap}"

    feature_cols = bundle["feature_cols"]
    pipe = bundle["pipeline"]
    label_map = bundle["label_map"]

    X_test = test_df[feature_cols].copy()
    X_test_scaled = pipe.named_steps["scaler"].transform(X_test)  # HANYA transform!
    raw_preds = pipe.predict(X_test)  # Prediksi murni tanpa fit ulang!

    # -------------------------------------------------------------------------
    # 1. EVALUASI METRIK PADA HOLD-OUT TEST SET (26 SKU TAK TERLIHAT)
    # -------------------------------------------------------------------------
    sil_test = float(silhouette_score(X_test_scaled, raw_preds))
    dbi_test = float(davies_bouldin_score(X_test_scaled, raw_preds))
    ch_test = float(calinski_harabasz_score(X_test_scaled, raw_preds))
    sample_sils = silhouette_samples(X_test_scaled, raw_preds)

    detail = test_df[
        ["product_id", "nama_produk", "kategori", "jumlah_stok", "batas_minimum", "selisih_stok", "rasio_stok_minimum", "status_stok"]
    ].copy()
    detail["cluster_id"] = [label_map[int(c)]["cluster_id"] for c in raw_preds]
    detail["cluster_label"] = [label_map[int(c)]["cluster_label"] for c in raw_preds]
    detail["silhouette_sample"] = np.round(sample_sils, 4)
    detail.to_csv(ARTIFACT_DIR / "test_predictions_detail.csv", index=False)

    print("=" * 88)
    print("1. HASIL PENGUJIAN MODEL PADA HOLD-OUT TEST SET (20% = 26 SKU DI LUAR TRAINING)")
    print("=" * 88)
    print(f"Model Diuji              : {bundle['model_version']}")
    print(f"Overlap Train vs Test    : 0 produk (100% data tak terlihat saat training)")
    print(f"Test Silhouette Score    : {sil_test:.4f}  (semakin mendekati 1.0 semakin baik)")
    print(f"Test Davies-Bouldin Index: {dbi_test:.4f}  (semakin mendekati 0.0 semakin baik)")
    print(f"Test Calinski-Harabasz   : {ch_test:.2f}")

    print("\nDistribusi & Rata-Rata Silhouette per Cluster pada Test Set:")
    per_cluster = (
        detail.groupby(["cluster_id", "cluster_label"])
        .agg(
            jumlah_sku_test=("product_id", "count"),
            rata_rasio=("rasio_stok_minimum", "mean"),
            rata_selisih=("selisih_stok", "mean"),
            rata_silhouette=("silhouette_sample", "mean"),
        )
        .round(3)
    )
    print(per_cluster.to_string())

    # Sanity check kesesuaian bisnis pada data uji
    habis_test = detail[detail["status_stok"] == "Habis"]
    over_test = detail[detail["rasio_stok_minimum"] >= 3.0]
    sanity_habis_ok = bool((habis_test["cluster_id"].isin([0, 1])).all())
    sanity_over_ok = bool((over_test["cluster_id"] == 3).all()) if len(over_test) > 0 else True
    print(f"\nSanity Check Bisnis (Test Set):")
    print(f"  • Semua SKU 'Habis' di Test masuk Cluster Kritis/Menipis : {sanity_habis_ok}")
    print(f"  • Semua SKU 'Overstock (≥3.0x)' masuk Cluster Overstock  : {sanity_over_ok}")

    # -------------------------------------------------------------------------
    # 2. STRESS TEST & EDGE-CASE UNSEEN INPUTS (6 SKENARIO BARU)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("2. PENGUJIAN SKENARIO EKSTREM & PRODUK BARU (100% DI LUAR DATASET)")
    print("=" * 88)
    edge_cases = [
        ("Stok Habis Total (0 / 10)", 0, 10, [0, 1]),
        ("Stok Sangat Kritis (1 / 15)", 1, 15, [0]),
        ("Tepat di Batas Minimum (10 / 10)", 10, 10, [1]),
        ("Stok Sehat Normal (20 / 10)", 20, 10, [2]),
        ("Baru Kulakan 1 Dus Besar (45 / 10)", 45, 10, [3]),
        ("Skala Kecil tapi Overstock (12 / 3)", 12, 3, [3]),
    ]
    edge_results = []
    for desc, stok, bmin, expected_ids in edge_cases:
        pred = predict_single_safe(bundle, stok, bmin)
        ok = pred["cluster_id"] in expected_ids
        edge_results.append(
            {
                "skenario": desc,
                "jumlah_stok": stok,
                "batas_minimum": bmin,
                "pred_cluster_id": pred["cluster_id"],
                "pred_cluster_label": pred["cluster_label"],
                "sesuai_harapan": ok,
            }
        )
        status_str = "LULUS" if ok else "PERLU CEK"
        print(f"  [{status_str}] {desc:<36} -> Cluster {pred['cluster_id']}: {pred['cluster_label']}")

    # -------------------------------------------------------------------------
    # 3. PENGUJIAN GUARDRAIL INPUT TIDAK VALID (SIMULASI FASTAPI HTTP 422)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("3. PENGUJIAN PENOLAKAN INPUT TIDAK VALID (GUARDRAIL FASTAPI)")
    print("=" * 88)
    invalid_cases = [
        ("Stok negatif (-5, 10)", -5, 10),
        ("Batas minimum nol (10, 0)", 10, 0),
        ("Batas minimum negatif (10, -2)", 10, -2),
        ("Nilai NaN (NaN, 10)", np.nan, 10),
        ("Tipe string ('sepuluh', 10)", "sepuluh", 10),
    ]
    invalid_rejected_all = True
    for desc, stok, bmin in invalid_cases:
        try:
            predict_single_safe(bundle, stok, bmin)
            invalid_rejected_all = False
            print(f"  [GAGAL] {desc:<32} -> Seharusnya ditolak!")
        except ValueError as err:
            print(f"  [LULUS] {desc:<32} -> Ditolak dengan pesan: {err}")

    # -------------------------------------------------------------------------
    # SIMPAN RINGKASAN JSON EVALUASI TEST SET
    # -------------------------------------------------------------------------
    summary = {
        "tanggal_pengujian": str(date.today()),
        "model_version": bundle["model_version"],
        "split_info": {
            "train_sku": int(len(train_df)),
            "test_sku": int(len(test_df)),
            "overlap_id": 0,
            "metode_split": "Stratified Hold-Out 80/20 (stratify=status_stok, random_state=42)",
        },
        "metrik_test_set": {
            "silhouette_score": round(sil_test, 4),
            "davies_bouldin_index": round(dbi_test, 4),
            "calinski_harabasz_index": round(ch_test, 2),
        },
        "sanity_check_bisnis": {
            "semua_habis_di_kritis_atau_menipis": sanity_habis_ok,
            "semua_overstock_di_cluster_overstock": sanity_over_ok,
            "semua_input_invalid_ditolak": invalid_rejected_all,
        },
        "hasil_edge_cases": edge_results,
    }
    out_json = ARTIFACT_DIR / "test_evaluation_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nDetail prediksi 26 SKU Test tersimpan ke : {ARTIFACT_DIR / 'test_predictions_detail.csv'}")
    print(f"Ringkasan evaluasi Test tersimpan ke     : {out_json}")


if __name__ == "__main__":
    run_unseen_model_testing()
