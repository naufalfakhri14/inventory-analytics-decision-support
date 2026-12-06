# Laporan Lengkap Proses & Pembelajaran Data Science — Tim A26-CS153

**Program**: Capstone Project Asah 2026 (*led by Dicoding, supported by GoTo*)  
**Tim**: A26-CS153 — **Warung Sembako Mbak Hesti** (Kedaton, Bandar Lampung)  
**Peran**: Data Science Specialist (DS-1 & DS-2)  
**Cakupan**: Seluruh perjalanan dari perancangan dataset sintetis berbasis data aktual UMKM hingga pemenuhan **16 poin Checklist Tech-Stack ASAH**.

---

## Peta Alur Kerja End-to-End

```mermaid
flowchart TD
    A["Dokumen Aktual UMKM (18 Hal. Catatan + 5 Faktur)"] --> B["Digitasi Mentah: raw_katalog_umkm_aktual.csv (325 baris)"]
    B --> C["Tahap 2: Data Wrangling (01_data_wrangling.py)"]
    C --> D["Revisi 1: master_produk_persediaan.csv (126 Fisik + 4 Non-Fisik)"]
    C --> E["riwayat_pergerakan_stok_sintetis.csv (117 baris, 30 SKU)"]
    D --> F["Tahap 1 & 3: 5 Pertanyaan Bisnis & EDA (02_eda_analisis_bisnis.py)"]
    E --> F
    F --> G["Tahap 4: 5 Visualisasi PNG & Rekomendasi (03_visualisasi_temuan.py)"]
    F --> H["Tahap 5: Paket Handoff FS & AE (04_export_handoff_tim.py)"]
    H --> I["Tahap 6: QA Otomatis 15 Uji (05_qa_verifikasi_akhir.py)"]
    D --> J["Tahap 8 & 9: Dasbor Interaktif Streamlit + Upload/API (dashboard_streamlit.py)"]
    D --> K["Tahap 10 & 12: Feature Engineering & Split 80/20 Anti-Leakage (06 & 07)"]
    K --> L["Tahap 13 & 14: Perbandingan 3 Algoritma & Ablasi Fitur (08 & 09)"]
    L --> M["Tahap 15 & 16: Uji Hold-Out 26 SKU & Laporan Model (10 & 11)"]
    M --> N["Artefak Final: final_clustering_bundle.joblib -> FastAPI AE-1"]
```

---

## Bagian 1: Glosarium Definisi & Konsep Inti yang Dipelajari

### 1. Konsep Data & Transparansi Sumber
- **Data Aktual UMKM (`aktual_umkm`)**: Data yang berasal dari catatan operasional pemilik warung dengan izin resmi (nama produk, pemasok referensi, isi kemasan, dan harga beli kulakan dari 18 halaman buku tulis & 5 faktur distributor resmi).
- **Data Sintetis Terstruktur (`sintetis_terstruktur`)**: Data buatan yang tidak diacak serampangan (*uniform random*), melainkan mengikuti pola domain ritel nyata (harga jual konsisten terhadap harga beli, margin wajar per kategori, batas minimum proporsional, serta 4 kondisi stok alami: habis, menipis, sehat, dan berlebih).
- ***Data Provenance* (Penanda Sumber Data)**: Pelabelan eksplisit asal setiap baris/kolom (`sumber_data_produk`, `sumber_data_persediaan`) agar data aktual dan sintetis tidak pernah tercampur atau diklaim keliru.
- **Data *Snapshot* vs *Longitudinal***: *Snapshot* adalah potret kondisi pada satu titik waktu (`master_produk_persediaan.csv`), sedangkan *longitudinal* adalah riwayat kejadian berurutan dari waktu ke waktu (`riwayat_pergerakan_stok_sintetis.csv`).
- ***Sales Velocity***: Metrik dinamis (*Sales Quantity*, *Average Daily Sales*, *Stock Turnover*, *Days of Inventory*, *Restock Frequency*) yang membutuhkan data POS historis & *lead time* pemasok. Karena dataset utama berupa *snapshot* tanpa POS, kita secara jujur tidak mengarang metrik ini dan telah menghapus label proksi `kelas_perputaran_abc` pada Revisi 1.
- ***Jenis Pengelolaan* (`fisik` vs `non_fisik`)**: Pemisahan 126 produk fisik dari 4 layanan digital (*Pulsa/Token*) agar `non_fisik` tidak masuk daftar restock maupun clustering.
- ***RBAC* (*Role-Based Access Control*)**: Pembagian hak akses di mana `Pemilik Warung` (*Bu Hesti*) berwenang melakukan `penyesuaian_stok`, sedangkan `Penjaga Warung` hanya mencatat `barang_masuk` dan `barang_keluar`.

### 2. Konsep Data Wrangling
- ***Gathering Data***: Mengumpulkan seluruh sumber data ke dalam DataFrame Python.
- ***Assessing Data***: Mengaudit kualitas data (*missing values*, tipe campuran, duplikasi, inkonsistensi teks/typo, dan anomali nilai).
- ***Cleaning Data***: Standardisasi teks, *parsing* angka & satuan (`6 psg` → `6.0` & `psg`), karantina baris tanpa harga ke `audit_anomali_raw.csv`, imputasi kalkulatif (`harga_kemasan / isi_kemasan`), dan deduplikasi berbasis prioritas (Faktur Resmi > Harga Satuan Terendah).

### 3. Konsep Analisis Data, Statistik, & Indikator Bisnis
- **Aturan Deterministik `status_stok`**: `Habis` (`stok == 0`), `Menipis` (`0 < stok <= batas_minimum`), `Normal` (`stok > batas_minimum`).
- **Fitur Turunan Snapshot Jujur**: `selisih_stok = jumlah_stok - batas_minimum`, `rasio_stok_minimum = jumlah_stok / batas_minimum`, `nilai_persediaan = jumlah_stok * harga_beli_satuan_aktual`, dan `estimasi_tutup_defisit = sum(max(0, batas_minimum - jumlah_stok) * harga_beli_satuan_aktual)`.
- **Hukum Pareto (80/20)** & ***Skewness***: 3 dari 10 kategori menyumbang **64,3%** nilai modal persediaan; 4 pemasok utama menyumbang **52,4%** kebutuhan restock; nilai Rupiah ritel bersifat *right-skewed*.

### 4. Konsep Feature Engineering, Transformasi, & Anti-Leakage
- **Transformasi `log1p`**: $y = \ln(1 + x)$ untuk meredam *skewness* `nilai_persediaan` dan aman bagi stok `0`.
- ***StandardScaler* ($z$-score)**: Menyetarakan skala fitur ($z = (x - \mu) / \sigma$) agar fitur berskala besar tidak mendominasi jarak Euclidean.
- ***Stratified Hold-Out Split* (80/20)**: 100 SKU Train / 26 SKU Test dengan proporsi `Habis/Menipis/Normal` seimbang.
- **Anti *Data Leakage***: `StandardScaler.fit()` hanya pada `X_train` dalam `Pipeline`, 0 overlap `product_id`, `status_stok` tidak masuk fitur input, dan penyimpanan satu artefak `.joblib` agar bebas *train–serving skew*.

### 5. Konsep Pemodelan Clustering & Metrik Evaluasi
- **K-Means** (partisi centroid, `.predict()` *native*), **Agglomerative Ward + NearestCentroid** (hierarkis deterministik), dan **GMM** (probabilistik elips).
- **Metrik**: *Silhouette Score* (makin tinggi makin baik), *Davies-Bouldin Index* (makin rendah makin baik), *Calinski-Harabasz Index*, dan *Adjusted Rand Index / ARI* (stabilitas lintas *random seed*).
- **Pelabelan Interpretatif**: Pemetaan deterministik centroid ke 4 profil bisnis (*Stok Kritis, Menipis, Sehat, Overstock*) berdasarkan urutan `rasio_stok_minimum` & `selisih_stok`.

---

## Bagian 2: Ringkasan Checklist #1 s.d. #16

1. **#1 Pertanyaan Bisnis**: 5 pertanyaan terukur (PB-1..PB-5) di `02_eda_analisis_bisnis.py`.
2. **#2 Data Wrangling**: Gathering, Assessing, Cleaning 325 baris raw di `01_data_wrangling.py`.
3. **#3 Analisis Data (EDA)**: Jawaban kuantitatif PB-1..PB-5 + ekspor `hasil_analisis_persediaan.json` di `02_eda_analisis_bisnis.py`.
4. **#4 Temuan & Rekomendasi**: 5 grafik PNG di `03_visualisasi_temuan.py` + rekomendasi operasional & teknis.
5. **#5 Handoff Tim**: Paket `./handoff/` di `04_export_handoff_tim.py` + `HANDOFF_GUIDE_TIM.md`.
6. **#6 QA Verifikasi Akhir**: 15 kasus uji otomatis di `05_qa_verifikasi_akhir.py` + `CHECKLIST_QA_DS.md`.
7. **#7 Masalah UMKM & Peran Data**: Dokumentasi akar masalah & alur lintas role di `ANALISIS_MASALAH_DAN_PERAN_DATA.md`.
8. **#8 Dasbor Streamlit**: Dasbor interaktif 5 tab di `dashboard_streamlit.py`.
9. **#9A & #9B Indikator, Filter, & Pembaruan Data**: 8 KPI dinamis, 5 preset bisnis, 7 filter, upload CSV, & koneksi REST API/URL CSV di `dashboard_streamlit.py`.
10. **#10 Feature Engineering & Pelabelan**: Pipeline fitur, `log1p`, `StandardScaler`, `.joblib`, & pelabelan centroid di `06_feature_engineering_dan_transformasi.py`.
11. **#11 Kamus Data**: Kamus 6 atribut lintas seluruh tabel di `DATA_DICTIONARY.md`.
12. **#12 Train/Test Split & Anti-Leakage**: Split 80/20 terstratifikasi & audit 0 leakage di `07_train_test_split_dan_anti_leakage.py`.
13. **#13 Pengembangan Model**: Perbandingan 3 algoritma clustering (`k=2..6`) & bundel final di `08_pengembangan_dan_evaluasi_model.py`.
14. **#14 Evaluasi Pengaruh Feature Engineering**: Eksperimen ablasi 6 tahap di `09_evaluasi_pengaruh_feature_engineering.py`.
15. **#15 Pengujian Data di Luar Training**: Evaluasi 26 SKU Test, 6 *stress test*, & 5 guardrail input invalid di `10_pengujian_model_data_test.py`.
16. **#16 Perbandingan & Keterbatasan Model**: Generator laporan Markdown otomatis di `11_laporan_perbandingan_model.py`.

---

## Bagian 3: Urutan Eksekusi Lengkap di VS Code

```powershell
python -m pip install pandas numpy scipy scikit-learn joblib matplotlib streamlit plotly
python 01_data_wrangling.py
python 02_eda_analisis_bisnis.py
python 03_visualisasi_temuan.py
python 04_export_handoff_tim.py
python 05_qa_verifikasi_akhir.py
python 06_feature_engineering_dan_transformasi.py
python 07_train_test_split_dan_anti_leakage.py
python 08_pengembangan_dan_evaluasi_model.py
python 09_evaluasi_pengaruh_feature_engineering.py
python 10_pengujian_model_data_test.py
python 11_laporan_perbandingan_model.py
python -m streamlit run dashboard_streamlit.py
```
