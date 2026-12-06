# Laporan Perbandingan Model Clustering & Keterbatasannya — Tim A26-CS153

**UMKM**: Warung Sembako Mbak Hesti  
**Tanggal Evaluasi**: 2026-12-06  
**Pembagian Data**: Stratified Hold-Out 80/20 (stratify=status_stok, random_state=42) (100 Train / 26 Test, 0 overlap ID)  
**Fitur Input**: `jumlah_stok`, `batas_minimum`, `selisih_stok`, `rasio_stok_minimum` (diskalakan dengan `StandardScaler` yang di-`fit` hanya pada data Train)

---

## 1. Perbandingan 3 Algoritma pada Konfigurasi Target (`k = 4`)

| Algoritma | k | Train_Silhouette | Test_Silhouette | Train_DBI | Test_DBI | Train_CH | Min_Cluster_Size | Seed_Stability_ARI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GaussianMixture (GMM) | 4 | 0.4876 | 0.4794 | 0.7259 | 0.8762 | 85.27 | 6 | 0.995 |
| KMeans | 4 | 0.4866 | 0.4694 | 0.7236 | 0.5529 | 92.34 | 11 | 1.0 |
| Agglomerative (Ward) | 4 | 0.4396 | 0.3636 | 0.794 | 0.8384 | 86.48 | 7 | 1.0 |

## 2. Top-6 Konfigurasi Terbaik Lintas Nilai `k` (`k = 2..6`)

| Algoritma | k | Train_Silhouette | Test_Silhouette | Train_DBI | Test_DBI | Train_CH | Min_Cluster_Size | Seed_Stability_ARI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KMeans | 6 | 0.5396 | 0.5871 | 0.624 | 0.4285 | 130.01 | 6 | 0.9965 |
| GaussianMixture (GMM) | 5 | 0.4503 | 0.568 | 0.8541 | 0.4517 | 74.51 | 7 | 0.8174 |
| GaussianMixture (GMM) | 6 | 0.4843 | 0.5132 | 0.8415 | 1.3815 | 95.3 | 7 | 0.4567 |
| Agglomerative (Ward) | 2 | 0.5698 | 0.5061 | 0.5007 | 0.3241 | 53.91 | 7 | 1.0 |
| GaussianMixture (GMM) | 2 | 0.4751 | 0.4908 | 1.0343 | 0.7732 | 67.62 | 22 | 1.0 |
| Agglomerative (Ward) | 6 | 0.5424 | 0.4866 | 0.6241 | 0.4832 | 125.02 | 6 | 1.0 |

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
   - **Test Silhouette Score**: `0.4694`
   - **Test Davies-Bouldin Index**: `0.5529`
   - **Test Calinski-Harabasz Index**: `15.78`
   - **Sanity Check Bisnis**: Semua SKU `Habis` masuk cluster kritis/menipis (`True`), semua SKU `Overstock` masuk cluster overstock (`False`), dan seluruh input invalid ditolak (`True`).
3. **Kesiapan Produksi & Konsistensi Preprocessing**: Dapat disimpan sebagai satu bundel `final_clustering_bundle.joblib` beserta pemetaan label deterministik untuk di-*deploy* langsung oleh AE-1 pada REST API FastAPI.

---

## 5. Pengaruh Feature Engineering (Ringkasan Eksperimen Ablasi)

| Eksperimen | Dimensi | KM_Train_Sil | KM_Test_Sil | KM_Test_DBI | Delta_KM_Test_Sil | Delta_KM_Test_DBI |
| --- | --- | --- | --- | --- | --- | --- |
| Exp-1: Baseline Mentah (2 fitur) | 2 | 0.4506 | 0.4349 | 0.7212 | 0.0 | 0.0 |
| Exp-2: + selisih_stok (3 fitur) | 3 | 0.464 | 0.3903 | 0.5953 | -0.0446 | -0.1259 |
| Exp-3: + rasio_stok_minimum [Skenario A] (4 fitur) | 4 | 0.4866 | 0.4694 | 0.5529 | 0.0345 | -0.1683 |
| Exp-4A: + nilai_persediaan RAW tanpa log1p (5 fitur) | 5 | 0.4173 | 0.3631 | 0.7455 | -0.0718 | 0.0243 |
| Exp-4B: + log1p(nilai_persediaan) [Skenario B] (5 fitur) | 5 | 0.4369 | 0.4418 | 0.7208 | 0.0069 | -0.0004 |
| Exp-5: Skenario A + OneHot Kategori (14 fitur) | 14 | 0.3014 | 0.2856 | 0.8192 | -0.1493 | 0.098 |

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
