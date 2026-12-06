# 📦 Data Science & Inventory Analytics — Warung Sembako Mbak Hesti

**Capstone Project Asah 2026** (*led by Dicoding, supported by GoTo*)  
**ID Tim**: `A26-CS153` | **UMKM Mitra**: Warung Sembako Mbak Hesti (Kedaton, Bandar Lampung)  
**Modul**: Data Science Specialist (Data Wrangling, EDA, Visualisasi, Dasbor Streamlit, Feature Engineering, & Eksperimen Clustering)

---

## 1. Latar Belakang & Masalah UMKM

Warung Sembako Mbak Hesti mengelola ratusan jenis produk kebutuhan harian dari belasan pemasok grosir dan distributor resmi. Berdasarkan hasil wawancara tim dan observasi lapangan, terdapat 4 kendala utama:
1. **Pemantauan stok masih manual di rak** sehingga memakan waktu lama dan rawan terlewat.
2. **Penyusunan daftar belanja (*restock*) masih manual** dari buku catatan kulakan yang belum terstandarisasi (terdapat singkatan, typo, duplikasi lintas pemasok, dan selisih hitung).
3. **Informasi persediaan belum terpusat** antara Pemilik Warung dan Penjaga Warung (anggota keluarga), termasuk pencatatan penyusutan fisik (*rusak/bocor/pemakaian keluarga*).
4. **Belum tersedia sistem kasir (POS)** sehingga data riwayat penjualan harian per produk tidak tersedia secara terstruktur.

---

## 2. Peran Data dalam Solusi Tim A26-CS153

Data menjadi *single source of truth* yang menghubungkan seluruh komponen MVP tim:
- **PostgreSQL + Backend Express.js (FS-2, FS-3)**: Katalog bersih dan riwayat pergerakan menggerakkan status stok deterministik (`Normal`, `Menipis`, `Habis`, `Non-Fisik`), Daftar Restock, dan hak akses (RBAC).
- **Frontend React.js (FS-1)**: Menampilkan KPI dan ringkasan analisis persediaan dari `handoff/dashboard_analytics_summary.json`.
- **Model Clustering & FastAPI (AE-1)**: Menggunakan fitur *snapshot* jujur (`final_clustering_bundle.joblib`) untuk memberi profil karakteristik persediaan sebagai informasi pendukung.
- **Generative AI Assistant — Gemini API (AE-1, FS-2)**: Mengambil data faktual *read-only* langsung dari database agar jawaban AI tidak mengarang angka stok.

> Penjelasan detail tersedia pada [ANALISIS_MASALAH_DAN_PERAN_DATA.md](./ANALISIS_MASALAH_DAN_PERAN_DATA.md).

---

## 3. Struktur Repository

```text
capstone-a26-cs153-dataset/
├── README.md                                   # Dokumentasi utama modul Data Science
├── requirements.txt                            # Daftar seluruh dependensi Python
├── requirements_dashboard.txt                  # Dependensi minimal khusus deploy Streamlit
├── .gitignore                                  # Pengecualian .venv, .env, cache, dll.
│
├── raw_katalog_umkm_aktual.csv                 # [Aktual UMKM] 325 baris digitasi 18 hal. catatan + 5 faktur
├── master_produk_persediaan.csv                # [Hibrida] 126 SKU fisik aktual + 4 uji non_fisik (snapshot)
├── riwayat_pergerakan_stok_sintetis.csv        # [Sintetis] 117 log pergerakan 30 SKU (rekonsiliasi 100%)
│
├── 01_data_wrangling.py                        # Tahap 1: Gathering, Assessing, Cleaning & Audit Anomali
├── 02_eda_analisis_bisnis.py                   # Tahap 2: Analisis 5 Pertanyaan Bisnis + ekspor JSON
├── 03_visualisasi_temuan.py                    # Tahap 3: Pembuatan 5 grafik PNG resolusi tinggi
├── 04_export_handoff_tim.py                    # Tahap 4: Ekspor paket handoff FS-1, FS-2, FS-3, & AE-1
├── 05_qa_verifikasi_akhir.py                   # Tahap 5: 15 kasus uji QA otomatis + log 8 kolom
├── 06_feature_engineering_dan_transformasi.py  # Tahap 6: Feature engineering, log1p, StandardScaler, label
├── 07_train_test_split_dan_anti_leakage.py     # Tahap 7: Split 80/20 terstratifikasi & audit anti-leakage
├── 08_pengembangan_dan_evaluasi_model.py       # Tahap 8: Perbandingan K-Means, Agglomerative, & GMM
├── 09_evaluasi_pengaruh_feature_engineering.py # Tahap 9: Eksperimen ablasi 6 set fitur (Delta metrik)
├── 10_pengujian_model_data_test.py             # Tahap 10: Uji hold-out 26 SKU, 6 stress test, & guardrail
├── 11_laporan_perbandingan_model.py            # Tahap 11: Generator laporan perbandingan & keterbatasan
├── dashboard_streamlit.py                      # Dasbor Interaktif Streamlit + Plotly (Upload & API/CSV)
│
├── DATA_DICTIONARY.md                          # Kamus data lengkap seluruh tabel & kolom
├── ANALISIS_MASALAH_DAN_PERAN_DATA.md          # Identifikasi masalah UMKM & peran data lintas tim
├── HANDOFF_GUIDE_TIM.md                        # Panduan integrasi & kontrak API untuk FS & AE
├── CHECKLIST_QA_DS.md                          # Daftar periksa QA otomatis & validasi manual
├── LAPORAN_LENGKAP_DATA_SCIENCE_A26_CS153.md   # Laporan pembelajaran & glosarium end-to-end
│
├── charts/                                     # [Generated] 5 grafik PNG hasil 03_visualisasi_temuan.py
├── handoff/                                    # [Generated] Seed DB, Dashboard JSON, & Clustering CSV
└── artifacts_model/                            # [Generated] Split 80/20, .joblib, laporan model & ablasi
```

---

## 4. Sumber Data & Transparansi (*Data Provenance*)

Seluruh data memisahkan secara tegas antara **data aktual UMKM** dan **data sintetis eksperimen** sesuai ketentuan ASAH 2026:

| Dataset | Jumlah Baris | Status Sumber Data |
|---|---:|---|
| `raw_katalog_umkm_aktual.csv` | 325 | **100% Aktual UMKM** (18 halaman buku catatan kulakan + 5 faktur distributor resmi 04–05 Nov 2026) |
| `master_produk_persediaan.csv` | 130 | **Hibrida Terdokumentasi**: 126 katalog & harga beli aktual UMKM + 4 item uji `non_fisik`; stok, batas minimum, & harga jual bersifat sintetis terstruktur |
| `riwayat_pergerakan_stok_sintetis.csv` | 117 | **Sintetis Berbasis Faktur & Simulasi** (01–27 Nov 2026, 30 SKU sampel; saldo akhir cocok 100% dengan master) |

Detail tipe data, satuan, rentang nilai, rumus turunan, dan aturan bisnis terdokumentasi di [DATA_DICTIONARY.md](./DATA_DICTIONARY.md).

---

## 5. Cara Instalasi & Menjalankan Secara Berurut

### A. Persiapan Lingkungan Python (Disarankan memakai `.venv`)
```bash
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### B. Urutan Eksekusi Pipeline End-to-End

#### Tahap 1 — Data Wrangling, Analisis Bisnis, Visualisasi, Handoff, & QA
```bash
python 01_data_wrangling.py             # Menghasilkan cleaned_katalog_umkm_wrangled.csv & audit_anomali_raw.csv
python 02_eda_analisis_bisnis.py        # Menjawab PB-1 s.d. PB-5 & ekspor hasil_analisis_persediaan.json
python 03_visualisasi_temuan.py         # Menghasilkan 5 grafik PNG di folder ./charts/
python 04_export_handoff_tim.py         # Menghasilkan paket integrasi tim di folder ./handoff/
python 05_qa_verifikasi_akhir.py        # Menjalankan 15 uji QA & ekspor laporan_hasil_pengujian_ds.csv
```

#### Tahap 2 — Feature Engineering, Split Anti-Leakage, Modeling, Ablasi, & Pengujian Data Test
```bash
python 06_feature_engineering_dan_transformasi.py  # Feature engineering, log1p, StandardScaler, pelabelan
python 07_train_test_split_dan_anti_leakage.py     # Split 80/20 terstratifikasi (100 Train / 26 Test)
python 08_pengembangan_dan_evaluasi_model.py       # Bandingkan K-Means, Agglomerative, GMM + simpan .joblib
python 09_evaluasi_pengaruh_feature_engineering.py # Eksperimen ablasi 6 konfigurasi fitur (Delta metrik)
python 10_pengujian_model_data_test.py             # Uji 26 SKU hold-out, 6 stress test, & 5 input invalid
python 11_laporan_perbandingan_model.py            # Susun artifacts_model/PERBANDINGAN_DAN_KETERBATASAN_MODEL.md
```

#### Tahap 3 — Menjalankan Dasbor Interaktif Streamlit
```bash
python -m streamlit run dashboard_streamlit.py
```
Dasbor menyediakan **8 indikator bisnis dinamis**, **5 mode tampilan cepat**, **7 filter relevan**, serta **3 mode sumber data** (*File Lokal Default*, *Unggah File CSV Baru*, dan *Koneksi REST API Backend / URL CSV Online*).

---

## 6. Ringkasan Temuan Analisis Utama (PB-1 s.d. PB-5)

1. **Status Persediaan (PB-1)**: Dari `126` SKU fisik, **`42` SKU (`33,33%`)** masuk daftar restock aktif (`11` Habis, `31` Menipis) dan `84` SKU (`66,67%`) berstatus Normal. Sebanyak `4` layanan digital (`non_fisik`) dipisahkan agar tidak masuk daftar belanja fisik.
2. **Prioritas Kategori & Pemasok (PB-2)**: Kebutuhan restock tertinggi berada pada **Minuman (`7` SKU)**, **Mie & Makanan Instan (`6` SKU)**, dan **Rokok (`6` SKU)**. Empat pemasok utama (**Indogrosir, Indomarco, Wings, Unilever**) menampung **`52,4%`** (`22/42` SKU) dari total kebutuhan restock.
3. **Defisit Kritis vs *Overstock* (PB-3)**: Defisit terdalam tercatat pada *Indomie Soto* (`-20`), *Indomie Goreng* (`-16`), *Telur Ayam Ras 1 kg* (`-15`), dan *Minyak Goreng 1 L* (`-12`). Sebaliknya, terdapat **`20` SKU** dengan rasio stok `3,60x–4,33x` batas minimum (*Permen, ATK, Korek Gas, Intermie*).
4. **Konsentrasi Nilai Modal Persediaan (PB-4)**: Dari total nilai modal snapshot **Rp9.497.166**, **`64,3%`** terkonsentrasi pada 3 kategori utama: **Rokok (`31,09%`)**, **Minuman (`16,70%`)**, dan **Sembako & Bahan Masak (`16,51%`)**.
5. **Pergerakan & Penyesuaian Sampel (PB-5)**: Pada 30 SKU sampel (01–27 Nov 2026), rata-rata barang keluar lebih tinggi saat akhir pekan, dan terdapat `4` catatan *stock opname* fisik (`-5` unit akibat pecah/bocor/pemakaian keluarga) yang seluruhnya dicatat oleh `Pemilik Warung`.

---

## 7. Ringkasan Model Clustering & Evaluasi

- **Pendekatan**: *Unsupervised Learning* (Clustering Profil Persediaan) menggunakan 4 fitur snapshot jujur (`jumlah_stok`, `batas_minimum`, `selisih_stok`, `rasio_stok_minimum`) yang diskalakan dengan `StandardScaler` di dalam `Pipeline` (di-`fit` **hanya** pada 80% Train Set untuk mencegah *data leakage*).
- **Model yang Dibandingkan**: **K-Means**, **Agglomerative Clustering (Ward) + NearestCentroid**, dan **Gaussian Mixture Model (GMM)** untuk $k = 2..6$.
- **Model Terpilih**: **K-Means ($k=4$)** dalam bundel `artifacts_model/final_clustering_bundle.joblib` yang memisahkan 4 profil operasional (*Stok Kritis / Defisit Dalam*, *Stok Menipis*, *Stok Sehat*, *Stok Berlebih / Indikasi Overstock*) dan mendukung `.predict()` *native* untuk REST API FastAPI.
- **Laporan Lengkap Metrik Aktual**: Jalankan `11_laporan_perbandingan_model.py` untuk menghasilkan `artifacts_model/PERBANDINGAN_DAN_KETERBATASAN_MODEL.md`.

---

## 8. Panduan Integrasi untuk Anggota Tim Lain

Lihat [HANDOFF_GUIDE_TIM.md](./HANDOFF_GUIDE_TIM.md) untuk kontrak JSON, skema *seeding*, aturan RBAC, dan contoh kasus uji Postman:
- **FS-2 & FS-3 (Express.js + PostgreSQL Neon)**: `handoff/seed_products_postgres.json` & `handoff/seed_stock_movements_postgres.json`.
- **FS-1 (React.js + Vite)**: `handoff/dashboard_analytics_summary.json` & `charts/fig1_*.png` s.d. `fig5_*.png`.
- **AE-1 (FastAPI + Gemini API)**: `handoff/dataset_clustering_ready.csv`, `handoff/fastapi_clustering_sample_request.json`, dan `artifacts_model/final_clustering_bundle.joblib`.

---

## 9. Keterbatasan & Etika Data

1. Angka `jumlah_stok`, `batas_minimum`, `harga_jual`, dan `riwayat_pergerakan_stok` adalah **data sintetis terstruktur** untuk pembelajaran & pengujian MVP, bukan kondisi stok aktual rak warung.
2. Karena dataset utama berupa *snapshot* tanpa sistem POS dan tanpa *lead time* pemasok, metrik *sales velocity* (*average daily sales*, *stock turnover*, *days of inventory*) sengaja **tidak dikarang**.
3. Estimasi margin tidak digunakan sebagai laporan laba rugi aktual UMKM, dan hasil clustering hanya berfungsi sebagai **informasi pendukung** (tidak menggantikan aturan status stok & Daftar Restock, serta **bukan** prediksi pasti kehabisan stok).

---

## 10. Daftar Anggota Tim A26-CS153

| ID Peserta | Nama | Peran |
|---|---|---|
| `FS471B6Y1121` | Muhammad Defrizal | AI Full-Stack Developer (FS-1) |
| `FS471B6Y0121` | Akbar Vabiansyah | AI Full-Stack Developer (FS-2) |
| `FS471B6Y1867` | Dika Ramadhani | AI Full-Stack Developer (FS-3) |
| `DS119B6Y1346` | Naufal Fakhri | Data Science Specialist (DS-1) |
| `DS702B6Y0244` | Aris Mulyadi | Data Science Specialist (DS-2) |
| `AE524B6Y1131` | Muhammad Fadhil Azkiya | Next-Gen AI Engineer (AE-1) |
