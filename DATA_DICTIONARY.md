# Kamus Data (Data Dictionary) & Panduan Isi Dataset — Tim A26-CS153

**UMKM**: Warung Sembako Mbak Hesti (Jl. Kiwi V No. 42, Kedaton, Bandar Lampung)  
**Use Case**: Pengelolaan Stok dan Penyusunan Daftar Restock Barang  
**Disusun oleh**: Data Science Specialist (DS-1 & DS-2) — Sesuai Checklist Tech-Stack ASAH 2026 (Item #11) & Project Plan Hal. 44

---

## 1. Peta Inventaris & Relasi Antar-Dataset

```
raw_katalog_umkm_aktual.csv (325 baris — 100% Aktual UMKM)
   ├──► [01_data_wrangling.py] ──► cleaned_katalog_umkm_wrangled.csv + audit_anomali_raw.csv
   └──► master_produk_persediaan.csv (130 baris: 126 fisik aktual + 4 non_fisik) [PK: product_id]
           ├──► riwayat_pergerakan_stok_sintetis.csv (117 baris, 30 SKU sampel) [FK: product_id]
           ├──► [04_export_handoff_tim.py] ──► ./handoff/ (Seed PostgreSQL, Dashboard JSON, Clustering CSV)
           └──► [06_feature_engineering_dan_transformasi.py] ──► ./artifacts_model/ (Fitur Skala, .joblib, Label Cluster)
```

| File Dataset | Baris × Kolom | Primary Key | Status Sumber Data | Pengguna Utama |
|---|---:|---|---|---|
| `raw_katalog_umkm_aktual.csv` | 325 × 9 | `raw_id` | **100% Aktual UMKM** (18 hal. catatan tangan + 5 faktur resmi 4–5 Nov 2026) | DS-1 (Audit & Data Wrangling) |
| `master_produk_persediaan.csv` | 130 × 19 | `product_id` | **Hibrida Terdokumentasi** (Katalog & harga beli aktual; stok, batas min, harga jual sintetis terstruktur) | DS-1, DS-2, FS-1, FS-2, AE-1 |
| `riwayat_pergerakan_stok_sintetis.csv` | 117 × 13 | `movement_id` | **Sintetis Berbasis Faktur & Simulasi** (01–27 Nov 2026; rekonsiliasi 100% ke master) | DS-2, FS-2, FS-3 |
| `handoff/dataset_clustering_ready.csv` | 126 × 12 | `product_id` | Turunan bersih khusus 126 SKU `fisik` (0 `NaN`) | AE-1 (Training & Evaluasi Clustering) |
| `artifacts_model/labeled_inventory_clusters.csv` | 126 × 23 | `product_id` | Hasil *feature engineering* & pelabelan interpretatif 4 profil persediaan | AE-1, DS-2, FS-1 |

---

## 2. Kamus Data Detail per Tabel

### Tabel A: `raw_katalog_umkm_aktual.csv` *(Data Mentah Aktual UMKM — Sebelum Wrangling)*

| Nama Kolom | Tipe Data | Satuan / Rentang | Contoh Nilai | Sumber | Definisi & Tujuan Penggunaan |
|---|---|---|---|---|---|
| `raw_id` | `string` | `RAW-001`..`RAW-325` | `RAW-149` | Sistem | ID unik baris hasil digitasi untuk *audit trail* wrangling. |
| `sumber_dokumen` | `string` | 3 kategori | `Buku Catatan Kulakan`, `Faktur Distributor`, `Kredit Nota` | Aktual UMKM | Menunjukkan asal dokumen fisik agar faktur resmi dapat diprioritaskan saat deduplikasi. |
| `halaman_atau_nota` | `string` | Teks referensi | `Hal 8`, `FG587225 (04-11-2026)` | Aktual UMKM | Nomor halaman buku tulis atau nomor faktur untuk verifikasi ulang dokumen asli. |
| `pemasok_raw` | `string` | Teks bebas | `Saudaraku`, `Indomarco`, `PT HM Sampoerna Tbk` | Aktual UMKM | Nama pemasok/grosir sesuai tulisan asli. |
| `nama_barang_raw` | `string` | Teks bebas | `Indomie gr`, `Pengapus`, `Samp mild 16` | Aktual UMKM | Nama produk mentah (mempertahankan singkatan/typo asli untuk bukti proses cleaning DS-1). |
| `isi_kemasan_raw` | `string` *(campuran)* | Angka / teks | `40`, `6 psg`, `1 dus`, *(kosong)* | Aktual UMKM | Jumlah isi per kemasan kulakan; dipecah menjadi angka & satuan saat cleaning. |
| `harga_kemasan_raw` | `float` | Rupiah (Rp) | `120000`, `48000` | Aktual UMKM | Harga beli total per kemasan/dus/slop sesuai catatan. |
| `harga_satuan_raw` | `float` | Rupiah (Rp) | `3000`, `26050`, *(kosong)* | Aktual UMKM | Harga beli satuan sesuai tulisan tangan/faktur; kosong bila belum dihitung di buku. |
| `catatan_raw` | `string` | Teks observasi | `Anomali hitung asli: 29000/30=967 tertulis 900` | Audit DS-1 | Menandai duplikasi lintas pemasok, tanda ditto, atau anomali hitung asli. |

---

### Tabel B: `master_produk_persediaan.csv` *(Dataset Utama — Snapshot Persediaan Jujur)*

| Nama Kolom | Tipe Data | Satuan / Rentang | Contoh Nilai | Sumber | Definisi & Tujuan Penggunaan |
|---|---|---|---|---|---|
| `product_id` | `string` | `PRD-001`..`PRD-130` | `PRD-016` | Sistem | Kunci utama (*Primary Key*) katalog produk lintas database & model. |
| `nama_produk` | `string` | Teks terstandarisasi | `Indomie Goreng` | Aktual UMKM (126) / Sintetis uji (4) | Nama produk bersih hasil standardisasi untuk pencarian & tampilan aplikasi. |
| `kategori` | `string` | 10 fisik + 1 digital | `Mie & Makanan Instan`, `Rokok`, `Layanan Digital` | Penetapan tim | Pengelompokan katalog untuk filter, EDA (PB-2 & PB-4), dan dashboard. |
| `satuan` | `string` | Satuan eceran | `pcs`, `kg`, `liter`, `bungkus`, `renceng`, `botol` | Aktual UMKM | Satuan pencatatan stok fisik di rak warung. |
| `pemasok_referensi` | `string` | Nama pemasok | `Indomarco`, `Indogrosir`, `PT HM Sampoerna Tbk` | Aktual UMKM | Pemasok rujukan utama untuk mengelompokkan daftar belanja restock (PB-2). |
| `jenis_pengelolaan` | `string` | `fisik` / `non_fisik` | `fisik` | Aturan Project Plan | Memisahkan barang berstok fisik dari layanan digital (*Pulsa/Token*) agar `non_fisik` tidak masuk daftar restock & clustering. |
| `harga_beli_satuan_aktual` | `float` | Rupiah (`> 0` / `NULL`) | `3000`, `26050` | Aktual UMKM | Harga modal beli satuan dari catatan/faktur; dasar perhitungan `nilai_persediaan`. `NULL` untuk `non_fisik`. |
| `harga_jual` | `int` | Rupiah (`> harga_beli`) | `3500`, `28000` | Sintetis | Estimasi harga jual eceran warung (kelipatan Rp500) untuk katalog aplikasi; perlu validasi pemilik. |
| `margin_rp` | `float` | Rupiah (`NULL` jika non-fisik) | `500`, `1950` | Turunan (`harga_jual - harga_beli`) | Estimasi selisih harga jual & beli satuan; **bukan** klaim laba bersih aktual (Project Plan hal. 29). |
| `margin_persen` | `float` | Persen `%` (`NULL` jika non-fisik) | `16.67`, `7.49` | Turunan (`margin_rp / harga_beli × 100`) | Persentase estimasi margin per produk; tidak dipakai sebagai fitur clustering. |
| `batas_minimum` | `int` | Unit (`> 0` / `NULL`) | `20`, `10`, `6` | Sintetis terstruktur | Ambang batas minimum stok untuk menentukan status `Menipis` & fitur model clustering. |
| `jumlah_stok` | `int` | Unit (`≥ 0` / `NULL`) | `4`, `0`, `38` | Sintetis terstruktur | Jumlah stok fisik saat snapshot (`2026-11-27`); fitur utama EDA & clustering. |
| `selisih_stok` | `int` | Unit (`-20` s.d. `+50`) | `-16`, `+18` | Turunan (`jumlah_stok - batas_minimum`) | Defisit (negatif) atau surplus (positif) stok terhadap batas minimum; dipakai pada PB-3 & Clustering. |
| `rasio_stok_minimum` | `float` | Kali (`0.00` s.d. `4.33`) | `0.20`, `1.90`, `4.00` | Turunan (`jumlah_stok / batas_minimum`) | Kecukupan stok relatif (*scale-invariant*); fitur utama PB-3, indikator *overstock*, & Clustering. |
| `nilai_persediaan` | `float` | Rupiah (`≥ 0` / `NULL`) | `12000`, `368000` | Turunan (`jumlah_stok × harga_beli`) | Total modal persediaan yang tersimpan per SKU; dipakai pada PB-4 & Skenario B Clustering. |
| `status_stok` | `string` | 4 nilai | `Normal`, `Menipis`, `Habis`, `Non-Fisik` | Aturan deterministik | `Habis` (`0`), `Menipis` (`1..min`), `Normal` (`>min`), `Non-Fisik` (`jenis_pengelolaan=non_fisik`). **Bukan** fitur input clustering. |
| `sumber_data_produk` | `string` | 3 nilai | `aktual_umkm_catatan`, `aktual_umkm_faktur`, `sintetis_uji_non_fisik` | Metadata | Penanda transparansi asal katalog produk (Project Plan hal. 8 & 31). |
| `sumber_data_persediaan` | `string` | 2 nilai | `sintetis_terstruktur`, `sintetis_uji_non_fisik` | Metadata | Penanda transparansi asal nilai stok & batas minimum. |
| `catatan_validasi` | `string` | Teks audit | `Ref Hal 8 (120000/40=3000)` | Audit DS-1 | Referensi halaman/faktur asli serta item yang perlu dikonfirmasi ulang bersama Mbak Hesti. |

---

### Tabel C: `riwayat_pergerakan_stok_sintetis.csv` *(Log Pergerakan Sampel 30 SKU, 01–27 Nov 2026)*

| Nama Kolom | Tipe Data | Satuan / Rentang | Contoh Nilai | Sumber | Definisi & Tujuan Penggunaan |
|---|---|---|---|---|---|
| `movement_id` | `string` | `MOV-001`..`MOV-117` | `MOV-027` | Sistem | Kunci utama (*Primary Key*) catatan pergerakan stok. |
| `tanggal` | `date` (`YYYY-MM-DD`) | `2026-11-01`..`2026-11-27` | `2026-11-05` | Sintetis / Faktur | Tanggal kejadian pergerakan stok; dasar analisis tren & Hari Kerja vs Akhir Pekan (PB-5). |
| `waktu` | `time` (`HH:MM:SS`) | `08:00`..`19:00` | `10:40:00` | Sintetis / Faktur | Waktu pencatatan transaksi untuk menjaga urutan kronologis saldo berjalan. |
| `product_id` | `string` | Foreign Key | `PRD-032` | Relasi Master | Menghubungkan riwayat ke `master_produk_persediaan.csv`. |
| `nama_produk` | `string` | Teks terstandarisasi | `Sampoerna A Mild 12` | Relasi Master | Nama produk untuk keterbacaan tabel riwayat. |
| `jenis_pergerakan` | `string` | 3 nilai | `barang_masuk`, `barang_keluar`, `penyesuaian_stok` | Aturan Project Plan | Jenis perubahan stok (`barang_keluar` **tidak otomatis dianggap penjualan POS**). |
| `jumlah` | `int` | Unit (negatif hanya penyesuaian turun) | `12`, `-1` | Sintetis / Faktur | Besaran perubahan stok pada kejadian tersebut. |
| `stok_sebelum` | `int` | Unit (`≥ 0`) | `17` | Kalkulasi | Jumlah stok fisik tepat sebelum pencatatan. |
| `stok_sesudah` | `int` | Unit (`≥ 0`) | `16` | Kalkulasi | Jumlah stok fisik sesudah pencatatan; saldo terakhir tiap produk cocok 100% dengan master. |
| `pengguna` | `string` | Nama pengguna | `Bu Hesti`, `Rina`, `Budi` | Simulasi RBAC | Identitas pengguna aplikasi yang melakukan pencatatan. |
| `peran_pengguna` | `string` | 2 peran | `Pemilik Warung`, `Penjaga Warung` | Aturan RBAC | Hanya `Pemilik Warung` yang berwenang mencatat `penyesuaian_stok`. |
| `keterangan` | `string` | Teks catatan | `Restock Faktur PT HM Sampoerna TTKG0104633110` | Audit | Alasan operasional (nomor faktur, keluar harian, atau hasil *stock opname*). |
| `sumber_data` | `string` | 2 nilai | `sintetis_berbasis_faktur`, `sintetis_simulasi` | Metadata | Membedakan restock yang mengacu faktur resmi 4–5 Nov vs simulasi harian. |

---

### Tabel D: Kolom Tambahan pada Artefak Model (`handoff/dataset_clustering_ready.csv` & `artifacts_model/labeled_inventory_clusters.csv`)

| Nama Kolom | Tipe Data | Satuan / Rentang | Contoh Nilai | Sumber | Definisi & Tujuan Penggunaan |
|---|---|---|---|---|---|
| `log1p_nilai_persediaan` | `float` | Skala log (`0.00`..`12.82`) | `11.5927` | Transformasi `np.log1p(nilai_persediaan)` | Meredam *right-skewness* nilai Rupiah sekaligus aman untuk stok `0` pada Skenario B Clustering. |
| `z_*` *(di file `features_scaled_*.csv`)* | `float` | $z$-score (mean `0`, std `1`) | `-1.1420`, `0.8753` | `StandardScaler` (`.joblib`) | Fitur numerik terskala untuk input langsung K-Means & Agglomerative Clustering. |
| `cluster_id` | `int` | `0, 1, 2, 3` | `0` | Model K-Means ($k=4$) | Identitas kelompok profil persediaan terurut deterministik dari rasio terendah ke tertinggi. |
| `cluster_label` | `string` | 4 profil bisnis | `Stok Kritis / Defisit Dalam` | Pelabelan Centroid | Nama karakteristik kelompok persediaan untuk tampilan UI & respons FastAPI. |
| `cluster_description` | `string` | Teks interpretasi | `Stok habis atau jauh di bawah batas minimum...` | Pelabelan Centroid | Penjelasan ringkas karakter cluster sebagai informasi pendukung (bukan prediksi pasti kehabisan stok). |

---

## 3. Aturan Bisnis, Validasi, & Keterbatasan Penggunaan

1. **Pengecualian `non_fisik`**: Seluruh query Daftar Restock, KPI stok fisik, dan input model Clustering **wajib memfilter `jenis_pengelolaan == 'fisik'`**.
2. **Kejujuran Fitur (Tanpa *Sales Velocity*)**: Dataset master bersifat **snapshot satu titik waktu** tanpa data POS dan tanpa *lead time* pemasok, sehingga metrik *Sales Quantity*, *Average Daily Sales*, *Stock Turnover*, *Days of Inventory*, dan *Restock Frequency* sengaja tidak dikarang.
3. **Keterbatasan Margin & Laba**: Kolom `margin_rp` dan `margin_persen` dihitung dari estimasi `harga_jual` sintetis dan tidak boleh dijadikan kesimpulan laba rugi aktual Warung Sembako Mbak Hesti (Project Plan hal. 29).
4. **Konfirmasi Lapangan**: 4 poin anomali catatan tangan (`PRD-002` Minyak Goreng `14850/4850`, selisih Marlboro Motion catatan vs faktur, anomali hitung Penggaris/Promag, serta satuan/kategori) terdokumentasi di `catatan_validasi` dan `audit_anomali_raw.csv` untuk konfirmasi ulang bersama pemilik warung.
