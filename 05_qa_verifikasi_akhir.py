"""
Tahap 6 Checklist Tech-Stack ASAH: Pengujian & Verifikasi Ketepatan Data serta Hasil Analisis (QA Akhir)
Capstone Project Asah 2026 - Tim A26-CS153 (Warung Sembako Mbak Hesti)

Memverifikasi 15 kasus uji otomatis (QA-01 s.d. QA-15) lintas:
- Dataset sumber & master (raw, master, riwayat)
- Artefak handoff untuk Full-Stack & AI Engineer (./handoff/)
- Grafik visualisasi (./charts/)
- Ekspor log hasil pengujian 8 kolom sesuai Project Plan Hal. 53 -> laporan_hasil_pengujian_ds.csv

Cara menjalankan (pastikan 01..04 sudah dijalankan terlebih dahulu):
    python 05_qa_verifikasi_akhir.py
"""

from pathlib import Path
from datetime import date
import json
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
HANDOFF_DIR = BASE_DIR / "handoff"
CHART_DIR = BASE_DIR / "charts"
OUT_QA_CSV = BASE_DIR / "laporan_hasil_pengujian_ds.csv"

TESTER = "Data Science Specialist (DS-1 / DS-2)"
TEST_DATE = str(date.today())


def run_qa_suite():
    results = []

    def record(qa_id, komponen, skenario, expected, fn, bukti):
        try:
            actual = fn()
            status = "BERHASIL"
            catatan = "Sesuai kriteria; siap digunakan pada solusi akhir."
        except Exception as exc:
            actual = f"GAGAL: {exc}"
            status = "PERLU PERBAIKAN"
            catatan = "Perbaiki inkonsistensi lalu jalankan ulang 05_qa_verifikasi_akhir.py."
        results.append(
            {
                "id_uji": qa_id,
                "komponen_diuji": komponen,
                "penguji_dan_tanggal": f"{TESTER} ({TEST_DATE})",
                "skenario_dan_input": skenario,
                "hasil_diharapkan": expected,
                "hasil_aktual": actual,
                "status_pengujian": status,
                "bukti_pengujian": bukti,
                "catatan_tindak_lanjut": catatan,
            }
        )

    raw_df = pd.read_csv(BASE_DIR / "raw_katalog_umkm_aktual.csv")
    master_df = pd.read_csv(BASE_DIR / "master_produk_persediaan.csv")
    mov_df = pd.read_csv(BASE_DIR / "riwayat_pergerakan_stok_sintetis.csv")

    fisik = master_df[master_df["jenis_pengelolaan"] == "fisik"].copy()
    non_fisik = master_df[master_df["jenis_pengelolaan"] == "non_fisik"].copy()

    # QA-01: Pemisahan sumber data & ketiadaan kolom proksi tak terdokumentasi
    def qa01():
        assert "sumber_data_produk" in master_df.columns and "sumber_data_persediaan" in master_df.columns
        assert "kelas_perputaran_abc" not in master_df.columns, "Kolom proksi ABC masih ada"
        sumber = master_df["sumber_data_produk"].value_counts().to_dict()
        return f"Sumber produk terpisah jelas: {sumber}; tanpa kolom proksi ABC."

    record(
        "QA-01",
        "Pemisahan Sumber Data & Kejujuran Fitur",
        "Cek keberadaan kolom penanda sumber dan ketiadaan kolom proksi ABC pada master_produk_persediaan.csv",
        "Kolom sumber lengkap dan tidak ada proksi kecepatan jual tak berdasar data",
        qa01,
        "master_produk_persediaan.csv + DATA_DICTIONARY.md",
    )

    # QA-02: Keunikan ID & tidak ada missing value pada kolom operasional fisik
    def qa02():
        assert raw_df["raw_id"].is_unique
        assert master_df["product_id"].is_unique
        assert mov_df["movement_id"].is_unique
        op_cols = [
            "product_id", "nama_produk", "kategori", "satuan", "harga_beli_satuan_aktual",
            "harga_jual", "margin_rp", "margin_persen", "batas_minimum", "jumlah_stok",
            "selisih_stok", "rasio_stok_minimum", "nilai_persediaan", "status_stok",
        ]
        null_fisik = int(fisik[op_cols].isna().sum().sum())
        assert null_fisik == 0, f"Ditemukan {null_fisik} nilai kosong pada produk fisik"
        return f"Seluruh ID unik (raw={len(raw_df)}, master={len(master_df)}, mov={len(mov_df)}); 0 missing value pada 126 SKU fisik."

    record(
        "QA-02",
        "Integritas Kunci & Kelengkapan Produk Fisik",
        "Uji keunikan primary key dan missing values pada 14 kolom operasional 126 produk fisik",
        "0 duplikat ID dan 0 missing value pada produk fisik",
        qa02,
        "Output assertion QA-02",
    )

    # QA-03: Validasi pengecualian produk non_fisik
    def qa03():
        assert len(non_fisik) == 4
        assert (non_fisik["status_stok"] == "Non-Fisik").all()
        assert non_fisik["jumlah_stok"].isna().all() and non_fisik["batas_minimum"].isna().all()
        return f"{len(non_fisik)} produk non_fisik berstatus 'Non-Fisik' dengan stok/batas minimum NULL."

    record(
        "QA-03",
        "Penanganan Produk Tanpa Stok Fisik",
        "Periksa 4 produk Layanan Digital pada master_produk_persediaan.csv",
        "Berstatus 'Non-Fisik' dan tidak ikut perhitungan stok fisik/restock",
        qa03,
        "PRD-127 s.d. PRD-130 pada master_produk_persediaan.csv",
    )

    # QA-04: Validasi batas domain numerik (tidak negatif / harga jual > beli)
    def qa04():
        assert (fisik["jumlah_stok"] >= 0).all()
        assert (fisik["batas_minimum"] > 0).all()
        assert (fisik["harga_beli_satuan_aktual"] > 0).all()
        assert (fisik["harga_jual"] > fisik["harga_beli_satuan_aktual"]).all()
        return "Semua stok >= 0, batas_minimum > 0, dan harga_jual > harga_beli_satuan_aktual."

    record(
        "QA-04",
        "Validasi Batas Nilai Numerik",
        "Cek nilai negatif/nol pada stok, batas minimum, harga beli, dan harga jual",
        "Tidak ada nilai di luar rentang bisnis wajar",
        qa04,
        "Output assertion QA-04",
    )

    # QA-05: Ketepatan seluruh rumus turunan (selisih, rasio, margin, nilai persediaan)
    def qa05():
        assert (fisik["selisih_stok"] == fisik["jumlah_stok"] - fisik["batas_minimum"]).all()
        assert np.allclose(fisik["rasio_stok_minimum"], np.round(fisik["jumlah_stok"] / fisik["batas_minimum"], 2), atol=1e-2)
        assert (fisik["margin_rp"] == fisik["harga_jual"] - fisik["harga_beli_satuan_aktual"]).all()
        assert np.allclose(fisik["margin_persen"], np.round(fisik["margin_rp"] / fisik["harga_beli_satuan_aktual"] * 100, 2), atol=1e-2)
        assert (fisik["nilai_persediaan"] == fisik["jumlah_stok"] * fisik["harga_beli_satuan_aktual"]).all()
        return f"5 fitur turunan 100% eksak; total nilai persediaan = Rp{int(fisik['nilai_persediaan'].sum()):,}."

    record(
        "QA-05",
        "Ketepatan Rumus Fitur Turunan",
        "Hitung ulang selisih_stok, rasio_stok_minimum, margin_rp, margin_persen, dan nilai_persediaan pada 126 SKU",
        "100% cocok dengan nilai tersimpan pada master_produk_persediaan.csv",
        qa05,
        "Output assertion QA-05",
    )

    # QA-06: Kepatuhan aturan deterministik status_stok Project Plan
    def qa06():
        def rule(r):
            if r["jumlah_stok"] == 0:
                return "Habis"
            return "Menipis" if r["jumlah_stok"] <= r["batas_minimum"] else "Normal"
        assert (fisik.apply(rule, axis=1) == fisik["status_stok"]).all()
        vc = fisik["status_stok"].value_counts().to_dict()
        return f"100% patuh aturan Project Plan: {vc}."

    record(
        "QA-06",
        "Aturan Penentuan Status Stok",
        "Bandingkan kolom status_stok terhadap aturan Habis (0), Menipis (1..min), Normal (>min)",
        "0 pelanggaran aturan pada 126 SKU fisik",
        qa06,
        "Output assertion QA-06",
    )

    # QA-07: Integritas aritmetika, non-negatif, & RBAC pada riwayat pergerakan stok
    def qa07():
        for _, r in mov_df.iterrows():
            if r["jenis_pergerakan"] == "barang_masuk":
                assert r["stok_sesudah"] == r["stok_sebelum"] + r["jumlah"]
            elif r["jenis_pergerakan"] == "barang_keluar":
                assert r["stok_sesudah"] == r["stok_sebelum"] - r["jumlah"] and r["stok_sesudah"] >= 0
            elif r["jenis_pergerakan"] == "penyesuaian_stok":
                assert r["stok_sesudah"] == r["stok_sebelum"] + r["jumlah"]
                assert r["peran_pengguna"] == "Pemilik Warung"
        adj_cnt = int((mov_df["jenis_pergerakan"] == "penyesuaian_stok").sum())
        return f"{len(mov_df)} baris riwayat lolos cek saldo berjalan; {adj_cnt} penyesuaian stok 100% oleh Pemilik Warung."

    record(
        "QA-07",
        "Konsistensi Riwayat Pergerakan & RBAC",
        "Audit saldo berjalan (sebelum/sesudah) dan hak akses peran pada 117 baris riwayat",
        "0 kesalahan hitung, 0 stok negatif, dan penyesuaian hanya oleh Pemilik Warung",
        qa07,
        "riwayat_pergerakan_stok_sintetis.csv",
    )

    # QA-08: Rekonsiliasi saldo akhir riwayat vs snapshot master
    def qa08():
        mov_sorted = mov_df.sort_values(["tanggal", "waktu", "movement_id"])
        last_bal = mov_sorted.groupby("product_id")["stok_sesudah"].last()
        master_bal = fisik.set_index("product_id")["jumlah_stok"]
        for pid, bal in last_bal.items():
            assert master_bal.loc[pid] == bal, f"Mismatch pada {pid}"
        return f"Saldo akhir seluruh {len(last_bal)} SKU sampel pada riwayat cocok 100% dengan master."

    record(
        "QA-08",
        "Rekonsiliasi Riwayat vs Snapshot Master",
        "Cocokkan stok_sesudah terakhir tiap produk di riwayat dengan jumlah_stok di master",
        "100% produk sampel memiliki saldo akhir identik",
        qa08,
        "Output rekonsiliasi QA-08",
    )

    # QA-09: Validasi artefak hasil wrangling (01_data_wrangling.py)
    def qa09():
        clean_p = BASE_DIR / "cleaned_katalog_umkm_wrangled.csv"
        audit_p = BASE_DIR / "audit_anomali_raw.csv"
        assert clean_p.exists() and audit_p.exists(), "Jalankan 01_data_wrangling.py terlebih dahulu"
        c_df = pd.read_csv(clean_p)
        a_df = pd.read_csv(audit_p)
        assert c_df["harga_satuan_final"].notna().all()
        return f"cleaned_katalog ({len(c_df)} baris, 0 harga kosong) & audit_anomali ({len(a_df)} temuan) terverifikasi."

    record(
        "QA-09",
        "Kelengkapan Bukti Data Wrangling",
        "Periksa keberadaan dan kelengkapan cleaned_katalog_umkm_wrangled.csv serta audit_anomali_raw.csv",
        "Kedua file ada dan 0 harga kosong pada hasil bersih",
        qa09,
        "cleaned_katalog_umkm_wrangled.csv & audit_anomali_raw.csv",
    )

    # QA-10: Cross-check JSON Dashboard Handoff vs Perhitungan Langsung Master
    def qa10():
        p = HANDOFF_DIR / "dashboard_analytics_summary.json"
        assert p.exists(), "Jalankan 04_export_handoff_tim.py terlebih dahulu"
        data = json.loads(p.read_text(encoding="utf-8"))
        kpi = data["kpi"]
        assert kpi["total_sku_fisik"] == len(fisik)
        assert kpi["total_sku_non_fisik"] == len(non_fisik)
        assert kpi["status_normal"] + kpi["status_menipis"] + kpi["status_habis"] == len(fisik)
        assert kpi["total_perlu_restock"] == int(fisik["status_stok"].isin(["Habis", "Menipis"]).sum())
        assert kpi["total_nilai_persediaan_rp"] == int(round(fisik["nilai_persediaan"].sum()))
        assert sum(r["total_sku"] for r in data["by_category"]) == len(fisik)
        assert sum(r["perlu_restock"] for r in data["by_category"]) == kpi["total_perlu_restock"]
        assert sum(r["jumlah_sku_restock"] for r in data["restock_by_supplier"]) == kpi["total_perlu_restock"]
        assert sum(r["nilai_persediaan_rp"] for r in data["by_category"]) == kpi["total_nilai_persediaan_rp"]
        return "Seluruh KPI, agregasi kategori, pemasok, dan total nilai persediaan di JSON cocok 100% dengan master CSV."

    record(
        "QA-10",
        "Konsistensi JSON Dashboard (FS-1/FS-2) vs Master",
        "Rekonsiliasi total SKU, status stok, jumlah restock, dan nilai persediaan pada dashboard_analytics_summary.json",
        "0 selisih antara hasil analisis Python dan JSON ekspor aplikasi",
        qa10,
        "handoff/dashboard_analytics_summary.json",
    )

    # QA-11: Ketersediaan metadata sumber & disclaimer di JSON Dashboard
    def qa11():
        p = HANDOFF_DIR / "dashboard_analytics_summary.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        meta = data.get("meta", {})
        assert len(meta.get("data_source_badge", "")) > 10
        assert len(meta.get("disclaimer", "")) > 20
        return "Badge sumber data & disclaimer non-POS/non-prediksi tersedia lengkap pada payload JSON."

    record(
        "QA-11",
        "Kepatuhan Metadata Sumber & Disclaimer UI",
        "Periksa field meta.data_source_badge dan meta.disclaimer pada dashboard_analytics_summary.json",
        "Tersedia keterangan sumber data aktual/sintetis dan keterbatasan analisis",
        qa11,
        "handoff/dashboard_analytics_summary.json",
    )

    # QA-12: Validasi dataset clustering siap training untuk AE-1
    def qa12():
        p = HANDOFF_DIR / "dataset_clustering_ready.csv"
        assert p.exists(), "Jalankan 04_export_handoff_tim.py terlebih dahulu"
        cdf = pd.read_csv(p)
        assert len(cdf) == len(fisik)
        assert cdf.isna().sum().sum() == 0
        assert "Non-Fisik" not in cdf["status_stok"].values
        assert np.allclose(cdf["log1p_nilai_persediaan"], np.round(np.log1p(cdf["nilai_persediaan"]), 4), atol=1e-4)
        return f"dataset_clustering_ready.csv ({len(cdf)} SKU fisik, 0 NaN, log1p terverifikasi) siap untuk AE-1."

    record(
        "QA-12",
        "Kesiapan Dataset Clustering (AE-1)",
        "Cek jumlah baris, 0 NaN, ketiadaan produk non-fisik, dan ketepatan log1p pada dataset_clustering_ready.csv",
        "126 SKU fisik bersih, 0 missing value, fitur skala siap training",
        qa12,
        "handoff/dataset_clustering_ready.csv",
    )

    # QA-13: Validasi file seed PostgreSQL (FS-2/FS-3)
    def qa13():
        p_prod = HANDOFF_DIR / "seed_products_postgres.json"
        p_mov = HANDOFF_DIR / "seed_stock_movements_postgres.json"
        assert p_prod.exists() and p_mov.exists(), "Jalankan 04_export_handoff_tim.py terlebih dahulu"
        prods = json.loads(p_prod.read_text(encoding="utf-8"))
        movs = json.loads(p_mov.read_text(encoding="utf-8"))
        assert len(prods) == len(master_df) and len(movs) == len(mov_df)
        nf = [x for x in prods if x["jenis_pengelolaan"] == "non_fisik"]
        assert all(x["jumlah_stok"] is None and x["batas_minimum"] is None for x in nf)
        return f"Seed JSON valid (products={len(prods)}, movements={len(movs)}); produk non_fisik bernilai JSON null."

    record(
        "QA-13",
        "Validasi File Seed PostgreSQL (FS-2/FS-3)",
        "Uji parsing JSON, jumlah record, dan representasi null pada produk non_fisik",
        "JSON valid tanpa NaN string, jumlah baris identik dengan master & riwayat",
        qa13,
        "handoff/seed_products_postgres.json & seed_stock_movements_postgres.json",
    )

    # QA-14: Validasi kontrak & test case FastAPI (AE-1 & Postman)
    def qa14():
        p = HANDOFF_DIR / "fastapi_clustering_sample_request.json"
        assert p.exists(), "Jalankan 04_export_handoff_tim.py terlebih dahulu"
        spec = json.loads(p.read_text(encoding="utf-8"))
        assert len(spec.get("invalid_requests_for_422_testing", [])) >= 4
        assert "valid_request_single" in spec and "valid_request_batch" in spec
        return f"Kontrak FastAPI valid ({len(spec['invalid_requests_for_422_testing'])} kasus uji invalid HTTP 422 siap untuk Postman)."

    record(
        "QA-14",
        "Kelengkapan Kontrak & Kasus Uji FastAPI",
        "Cek struktur request valid (single/batch) dan minimal 4 skenario input tidak valid",
        "Tersedia contoh payload valid, response, dan >=4 skenario error 422",
        qa14,
        "handoff/fastapi_clustering_sample_request.json",
    )

    # QA-15: Kelengkapan 5 grafik visualisasi (03_visualisasi_temuan.py)
    def qa15():
        expected_files = [
            "fig1_status_persediaan.png",
            "fig2_restock_per_kategori_pemasok.png",
            "fig3_defisit_vs_overstock.png",
            "fig4_pareto_nilai_persediaan.png",
            "fig5_pergerakan_stok_sampel.png",
        ]
        missing = [f for f in expected_files if not (CHART_DIR / f).exists() or (CHART_DIR / f).stat().st_size == 0]
        assert not missing, f"Grafik belum ada/kosong (jalankan 03_visualisasi_temuan.py): {missing}"
        return f"Seluruh {len(expected_files)} grafik PNG resolusi tinggi tersedia & tidak kosong di ./charts/."

    record(
        "QA-15",
        "Kelengkapan Visualisasi Temuan Bisnis",
        "Cek keberadaan dan ukuran > 0 byte untuk 5 file PNG hasil 03_visualisasi_temuan.py",
        "Seluruh 5 grafik PB-1 s.d. PB-5 tersedia siap dokumentasi",
        qa15,
        "charts/fig1_*.png s.d. fig5_*.png",
    )

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_QA_CSV, index=False)

    passed = int((res_df["status_pengujian"] == "BERHASIL").sum())
    failed = int((res_df["status_pengujian"] != "BERHASIL").sum())

    print("=" * 80)
    print(f"RINGKASAN QA VERIFIKASI AKHIR DATA SCIENCE: {passed}/{len(res_df)} BERHASIL | {failed} PERLU PERBAIKAN")
    print("=" * 80)
    print(res_df[["id_uji", "komponen_diuji", "status_pengujian", "hasil_aktual"]].to_string(index=False))
    print(f"\nLaporan pengujian 8 kolom tersimpan ke: {OUT_QA_CSV.name}")


if __name__ == "__main__":
    run_qa_suite()
