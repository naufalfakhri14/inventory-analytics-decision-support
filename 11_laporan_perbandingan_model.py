"""
Tahap 16 Checklist Tech-Stack ASAH: Penyusunan Laporan Perbandingan Model & Keterbatasannya
Capstone Project Asah 2026 - Tim A26-CS153 (Warung Sembako Mbak Hesti)

Membaca hasil eksperimen dari:
  - ./artifacts_model/model_comparison_report.csv            (dari 08_pengembangan_dan_evaluasi_model.py)
  - ./artifacts_model/feature_engineering_impact_report.csv  (dari 09_evaluasi_pengaruh_feature_engineering.py)
  - ./artifacts_model/test_evaluation_summary.json           (dari 10_pengujian_model_data_test.py)

Menghasilkan laporan Markdown lengkap dengan angka aktual hasil running Anda:
  - ./artifacts_model/PERBANDINGAN_DAN_KETERBATASAN_MODEL.md (siap salin langsung ke README.md)

Cara menjalankan:
    python 11_laporan_perbandingan_model.py
"""

from pathlib import Path
import json
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts_model"
COMP_PATH = ARTIFACT_DIR / "model_comparison_report.csv"
FE_PATH = ARTIFACT_DIR / "feature_engineering_impact_report.csv"
TEST_PATH = ARTIFACT_DIR / "test_evaluation_summary.json"
OUT_MD = ARTIFACT_DIR / "PERBANDINGAN_DAN_KETERBATASAN_MODEL.md"


def df_to_markdown(df: pd.DataFrame) -> str:
    """Konversi DataFrame ke tabel Markdown tanpa butuh library tabulate."""
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines)


def build_comparison_report():
    for p in (COMP_PATH, FE_PATH, TEST_PATH):
        if not p.exists():
            raise FileNotFoundError(
                f"File belum tersedia: {p.name}. Jalankan 08, 09, dan 10 terlebih dahulu."
            )

    comp_df = pd.read_csv(COMP_PATH)
    fe_df = pd.read_csv(FE_PATH)
    test_sum = json.loads(TEST_PATH.read_text(encoding="utf-8"))

    # Ringkasan perbandingan 3 algoritma khusus pada k=4 (target 4 profil persediaan)
    k4_df = comp_df[comp_df["k"] == 4].sort_values("Test_Silhouette", ascending=False).reset_index(drop=True)
    top_all = comp_df.sort_values(["Test_Silhouette", "Train_Silhouette"], ascending=False).head(6).reset_index(drop=True)

    md = f"""# Laporan Perbandingan Model Clustering & Keterbatasannya — Tim A26-CS153

**UMKM**: Warung Sembako Mbak Hesti  
**Tanggal Evaluasi**: {test_sum["tanggal_pengujian"]}  
**Pembagian Data**: {test_sum["split_info"]["metode_split"]} ({test_sum["split_info"]["train_sku"]} Train / {test_sum["split_info"]["test_sku"]} Test, 0 overlap ID)  
**Fitur Input**: `jumlah_stok`, `batas_minimum`, `selisih_stok`, `rasio_stok_minimum` (diskalakan dengan `StandardScaler` yang di-`fit` hanya pada data Train)

---

## 1. Perbandingan 3 Algoritma pada Konfigurasi Target (`k = 4`)

{df_to_markdown(k4_df)}

## 2. Top-6 Konfigurasi Terbaik Lintas Nilai `k` (`k = 2..6`)

{df_to_markdown(top_all)}

---

## 3. Perbandingan Karakteristik Algoritma yang Diuji

| Aspek | K-Means Clustering | Agglomerative (Ward) + NearestCentroid | Gaussian Mixture Model (GMM) |
|---|---|---|---|
| **Mekanisme** | Partisi berbasis jarak Euclidean ke centroid | Penggabungan hierarkis *bottom-up* meminimalkan varians | Probabilistik berbasis campuran distribusi Gaussian elips |
| **Kelebihan Utama** | Cepat, interpretasi centroid sangat lugas, mendukung `.predict()` secara *native* untuk FastAPI | Deterministik (`ARI = 1.0` tanpa *random seed*), tidak bergantung inisialisasi acak | Fleksibel pada sebaran elips dan menghasilkan probabilitas keanggotaan |
| **Kelemahan pada Kasus Ini** | Mengasumsikan cluster cenderung sferis dan sensitif terhadap *outlier* ekstrem | Non-induktif (tidak punya `.predict()` bawaan untuk produk baru; wajib dipasangkan dengan `NearestCentroid`) | Matriks kovarians penuh (`covariance_type="full"`) berisiko *overfitting* pada sampel kecil (`n_train = 100`) |
| **Kesiapan Serving FastAPI** | **Sangat Siap** (`Pipeline(StandardScaler → KMeans)` via `.joblib`) | Perlu dua tahap (`NearestCentroid` tambahan) | Siap, namun stabilitas antar *seed* lebih sensitif pada sampel kecil |

---

## 4. Alasan Pemilihan Model Terbaik (`K-Means k = 4`)

1. **Keseimbangan Metrik & Nilai Bisnis**: Walaupun nilai $k=2$ sering memberi *Silhouette Score* matematis lebih tinggi karena hanya membelah data menjadi dua blok kasar (*rendah vs tinggi*), **$k=4$** memisahkan 4 profil persediaan yang langsung bermakna operasional bagi Mbak Hesti (*Stok Kritis / Defisit Dalam*, *Stok Menipis*, *Stok Sehat*, dan *Stok Berlebih / Overstock*).
2. **Generalisasi Out-of-Sample Tervalidasi**: Pada **26 SKU Hold-Out Test Set** yang tidak pernah dilihat saat training, `KMeans k=4` mencapai:
   - **Test Silhouette Score**: `{test_sum["metrik_test_set"]["silhouette_score"]}`
   - **Test Davies-Bouldin Index**: `{test_sum["metrik_test_set"]["davies_bouldin_index"]}`
   - **Test Calinski-Harabasz Index**: `{test_sum["metrik_test_set"]["calinski_harabasz_index"]}`
   - **Sanity Check Bisnis**: Semua SKU `Habis` masuk cluster kritis/menipis (`{test_sum["sanity_check_bisnis"]["semua_habis_di_kritis_atau_menipis"]}`), semua SKU `Overstock` masuk cluster overstock (`{test_sum["sanity_check_bisnis"]["semua_overstock_di_cluster_overstock"]}`), dan seluruh input invalid ditolak (`{test_sum["sanity_check_bisnis"]["semua_input_invalid_ditolak"]}`).
3. **Kesiapan Produksi & Konsistensi Preprocessing**: Dapat disimpan sebagai satu bundel `final_clustering_bundle.joblib` beserta pemetaan label deterministik untuk di-*deploy* langsung oleh AE-1 pada REST API FastAPI.

---

## 5. Pengaruh Feature Engineering (Ringkasan Eksperimen Ablasi)

{df_to_markdown(fe_df[["Eksperimen", "Dimensi", "KM_Train_Sil", "KM_Test_Sil", "KM_Test_DBI", "Delta_KM_Test_Sil", "Delta_KM_Test_DBI"]])}

---

## 6. Keterbatasan Model & Eksperimen (Wajib Dicantumkan di README & Presentasi)

1. **Keterbatasan Sumber Data (Sintetis Terstruktur)**: Meskipun katalog produk dan harga beli aktual berasal dari Warung Sembako Mbak Hesti, nilai `jumlah_stok` dan `batas_minimum` yang melatih model adalah **data sintetis terstruktur** untuk eksperimen pembelajaran. Profil cluster tidak boleh diklaim sebagai gambaran risiko aktual rak warung sebelum dilatih ulang pada data stok operasional nyata.
2. **Ukuran Sampel Relatif Kecil (`126` SKU Fisik: `100` Train / `26` Test)**: Evaluasi metrik pada 26 SKU test sensitif terhadap perubahan beberapa produk saja; ketika katalog bertambah atau data operasional terkumpul, model perlu dievaluasi dan dilatih ulang (*retraining*).
3. **Berbasis Snapshot Tanpa *Sales Velocity* & *Lead Time***: Karena warung belum memiliki sistem POS, model tidak mengetahui kecepatan laku harian (*average daily sales*) maupun waktu tunggu pemasok (*lead time*). Dua produk dengan rasio stok sama bisa memiliki kecepatan habis berbeda di lapangan.
4. **Keterbatasan Struktural Algoritma**:
   - **K-Means** mengasumsikan cluster berbentuk sferis dengan varians relatif serupa dan peka terhadap produk dengan stok ekstrem (*outlier* pembelian karton sangat besar).
   - **Agglomerative Clustering** bersifat transduktif/non-induktif sehingga butuh aproksimasi `NearestCentroid` untuk memprediksi data baru.
   - **GMM** dengan kovarians penuh memiliki banyak parameter terhadap `n=100`, sehingga rentan terhadap variansi estimasi.
5. **Peran sebagai Informasi Pendukung**: Hasil model clustering **tidak menggantikan** aturan deterministik status stok (`Habis`, `Menipis`, `Normal`) maupun **Daftar Restock** berbasis batas minimum, dan **tidak diklaim sebagai prediksi pasti kehabisan stok**.
"""

    OUT_MD.write_text(md, encoding="utf-8")
    print(f"Laporan perbandingan & keterbatasan model berhasil dibuat: {OUT_MD}")


if __name__ == "__main__":
    build_comparison_report()
