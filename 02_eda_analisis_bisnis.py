"""
Tahap 3 Checklist Tech-Stack ASAH: Pengolahan & Analisis Data (EDA) untuk Menjawab 5 Pertanyaan Bisnis
Capstone Project Asah 2026 - Tim A26-CS153 (Warung Sembako Mbak Hesti)

Input  : master_produk_persediaan.csv, riwayat_pergerakan_stok_sintetis.csv
Output : hasil_analisis_persediaan.json (format terstruktur untuk integrasi Backend Express.js / Frontend React.js)

Cara menjalankan:
    python 02_eda_analisis_bisnis.py
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MASTER_PATH = BASE_DIR / "master_produk_persediaan.csv"
MOV_PATH = BASE_DIR / "riwayat_pergerakan_stok_sintetis.csv"
OUT_JSON = BASE_DIR / "hasil_analisis_persediaan.json"


def run_business_analysis():
    master = pd.read_csv(MASTER_PATH)
    mov = pd.read_csv(MOV_PATH)
    mov["tanggal_dt"] = pd.to_datetime(mov["tanggal"])

    fisik = master[master["jenis_pengelolaan"] == "fisik"].copy()
    non_fisik = master[master["jenis_pengelolaan"] == "non_fisik"].copy()

    # =========================================================================
    # PB-1: Komposisi Status Persediaan & Proporsi Daftar Restock
    # =========================================================================
    print("=" * 76)
    print("PB-1: KOMPOSISI STATUS PERSEDIAAN PRODUK FISIK & PROPORSI RESTOCK")
    print("=" * 76)

    status_counts = fisik["status_stok"].value_counts().reindex(["Normal", "Menipis", "Habis"], fill_value=0)
    status_pct = (status_counts / len(fisik) * 100).round(2)
    pb1_table = pd.DataFrame({"jumlah_sku": status_counts, "persen_%": status_pct})
    print(pb1_table.to_string())

    total_restock = int(status_counts["Menipis"] + status_counts["Habis"])
    pct_restock = round(total_restock / len(fisik) * 100, 2)
    print(f"\nTotal SKU Fisik     : {len(fisik)}")
    print(f"Total SKU Non-Fisik : {len(non_fisik)} (dikecualikan dari daftar restock fisik)")
    print(f"Perlu Restock Aktif : {total_restock} SKU ({pct_restock}%)")

    # =========================================================================
    # PB-2: Sebaran Risiko Restock per Kategori & Pemasok Referensi
    # =========================================================================
    print("\n" + "=" * 76)
    print("PB-2: DISTRIBUSI STATUS STOK PER KATEGORI & PRIORITAS PEMASOK RESTOCK")
    print("=" * 76)

    cat_ct = pd.crosstab(fisik["kategori"], fisik["status_stok"]).reindex(
        columns=["Habis", "Menipis", "Normal"], fill_value=0
    )
    cat_ct["Total_SKU"] = cat_ct.sum(axis=1)
    cat_ct["Perlu_Restock"] = cat_ct["Habis"] + cat_ct["Menipis"]
    cat_ct["Persen_Restock_%"] = (cat_ct["Perlu_Restock"] / cat_ct["Total_SKU"] * 100).round(2)
    cat_ct = cat_ct.sort_values(["Perlu_Restock", "Persen_Restock_%"], ascending=False)
    print("\n[2A] Tabel Status Persediaan per Kategori:")
    print(cat_ct.to_string())

    restock_df = fisik[fisik["status_stok"].isin(["Habis", "Menipis"])].copy()
    sup_restock = (
        restock_df.groupby("pemasok_referensi")
        .agg(
            jumlah_sku_restock=("product_id", "count"),
            jumlah_habis=("status_stok", lambda s: (s == "Habis").sum()),
            jumlah_menipis=("status_stok", lambda s: (s == "Menipis").sum()),
        )
        .sort_values(["jumlah_sku_restock", "jumlah_habis"], ascending=False)
    )
    print("\n[2B] Prioritas Pemasok Referensi untuk Belanja Restock:")
    print(sup_restock.to_string())

    # =========================================================================
    # PB-3: Tingkat Defisit Kritis vs Penumpukan Stok (Overstock)
    # =========================================================================
    print("\n" + "=" * 76)
    print("PB-3: ANALISIS DEFISIT KRITIS VS PENUMPUKAN STOK (OVERSTOCK)")
    print("=" * 76)

    desc_cols = ["jumlah_stok", "batas_minimum", "selisih_stok", "rasio_stok_minimum"]
    print("\n[3A] Statistik Deskriptif Fitur Persediaan (126 SKU Fisik):")
    print(fisik[desc_cols].describe().round(2).to_string())

    top_defisit = (
        fisik.sort_values(["selisih_stok", "rasio_stok_minimum"])
        .head(10)[["product_id", "nama_produk", "kategori", "jumlah_stok", "batas_minimum", "selisih_stok", "rasio_stok_minimum", "status_stok"]]
    )
    print("\n[3B] Top-10 Produk dengan Defisit Stok Terdalam:")
    print(top_defisit.to_string(index=False))

    overstock_df = fisik[fisik["rasio_stok_minimum"] >= 3.0].sort_values(
        ["rasio_stok_minimum", "selisih_stok"], ascending=False
    )
    print(f"\n[3C] Produk dengan Indikasi Overstock (rasio >= 3.0): {len(overstock_df)} SKU")
    print(
        overstock_df.head(10)[
            ["product_id", "nama_produk", "kategori", "jumlah_stok", "batas_minimum", "selisih_stok", "rasio_stok_minimum"]
        ].to_string(index=False)
    )

    # =========================================================================
    # PB-4: Distribusi & Konsentrasi Nilai Modal Persediaan per Kategori
    # =========================================================================
    print("\n" + "=" * 76)
    print("PB-4: DISTRIBUSI & KONSENTRASI NILAI PERSEDIAAN PER KATEGORI")
    print("=" * 76)

    total_nilai = float(fisik["nilai_persediaan"].sum())
    val_cat = (
        fisik.groupby("kategori")
        .agg(
            jumlah_sku=("product_id", "count"),
            total_nilai_rp=("nilai_persediaan", "sum"),
            rata_nilai_per_sku=("nilai_persediaan", "mean"),
            median_harga_beli=("harga_beli_satuan_aktual", "median"),
        )
        .sort_values("total_nilai_rp", ascending=False)
    )
    val_cat["kontribusi_%"] = (val_cat["total_nilai_rp"] / total_nilai * 100).round(2)
    val_cat["kumulatif_%"] = val_cat["kontribusi_%"].cumsum().round(2)
    print(val_cat.round(2).to_string())
    print(f"\nTotal Nilai Modal Persediaan Fisik (Snapshot): Rp {total_nilai:,.0f}")

    # =========================================================================
    # PB-5: Dinamika Pergerakan & Penyesuaian Stok (Subset 30 SKU, 1-27 Nov 2026)
    # =========================================================================
    print("\n" + "=" * 76)
    print("PB-5: DINAMIKA PERGERAKAN STOK SAMPEL (30 SKU, 01-27 NOV 2026)")
    print("=" * 76)

    mov_summary = (
        mov.groupby("jenis_pergerakan")
        .agg(
            jumlah_pencatatan=("movement_id", "count"),
            total_unit=("jumlah", "sum"),
            rata_unit=("jumlah", "mean"),
        )
        .round(2)
    )
    print("\n[5A] Ringkasan per Jenis Pergerakan:")
    print(mov_summary.to_string())

    keluar = mov[mov["jenis_pergerakan"] == "barang_keluar"].copy()
    keluar["tipe_hari"] = np.where(
        keluar["tanggal_dt"].dt.dayofweek >= 5, "Akhir Pekan (Sab-Min)", "Hari Kerja (Sen-Jum)"
    )
    hari_summary = (
        keluar.groupby("tipe_hari")
        .agg(
            frekuensi_keluar=("movement_id", "count"),
            total_unit_keluar=("jumlah", "sum"),
            rata_unit_per_catat=("jumlah", "mean"),
        )
        .round(2)
    )
    print("\n[5B] Perbandingan Barang Keluar: Hari Kerja vs Akhir Pekan:")
    print(hari_summary.to_string())

    adj = mov[mov["jenis_pergerakan"] == "penyesuaian_stok"][
        ["movement_id", "tanggal", "nama_produk", "jumlah", "pengguna", "peran_pengguna", "keterangan"]
    ]
    print("\n[5C] Audit Pencatatan Penyesuaian Stok (Stock Opname Fisik):")
    print(adj.to_string(index=False))

    # =========================================================================
    # EKSPOR RINGKASAN JSON UNTUK INTEGRASI BACKEND / FRONTEND (PROJECT PLAN HAL 32)
    # =========================================================================
    export_payload = {
        "metadata": {
            "tim": "A26-CS153",
            "umkm": "Warung Sembako Mbak Hesti",
            "periode_snapshot": "2026-11-27",
            "periode_riwayat_sampel": "2026-11-01 s.d. 2026-11-27 (30 SKU)",
            "sumber_data": "Katalog & harga beli aktual UMKM; stok, batas minimum, harga jual, dan riwayat pergerakan merupakan data sintetis terstruktur.",
            "catatan_batasan": "Bukan data POS/penjualan aktual dan bukan prediksi pasti kehabisan stok.",
        },
        "ringkasan_status_stok": {
            "total_sku_fisik": int(len(fisik)),
            "total_sku_non_fisik": int(len(non_fisik)),
            "normal": int(status_counts["Normal"]),
            "menipis": int(status_counts["Menipis"]),
            "habis": int(status_counts["Habis"]),
            "total_perlu_restock": total_restock,
            "persen_perlu_restock": pct_restock,
            "total_nilai_persediaan_rp": int(round(total_nilai)),
        },
        "distribusi_kategori": cat_ct.reset_index().to_dict(orient="records"),
        "nilai_persediaan_per_kategori": val_cat.reset_index().round(2).to_dict(orient="records"),
        "prioritas_pemasok_restock": sup_restock.reset_index().to_dict(orient="records"),
        "top_10_defisit": top_defisit.to_dict(orient="records"),
        "ringkasan_pergerakan_sampel": {
            "per_jenis": mov_summary.reset_index().to_dict(orient="records"),
            "hari_kerja_vs_akhir_pekan": hari_summary.reset_index().to_dict(orient="records"),
        },
    }

    OUT_JSON.write_text(
        json.dumps(
            export_payload,
            indent=2,
            ensure_ascii=False,
            default=lambda o: o.item() if hasattr(o, "item") else str(o),
        ),
        encoding="utf-8",
    )
    print(f"\nRingkasan analisis berhasil diekspor ke: {OUT_JSON.name}")


if __name__ == "__main__":
    run_business_analysis()
