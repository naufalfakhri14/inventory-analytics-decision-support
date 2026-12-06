# Analisis Masalah UMKM & Peran Data dalam Solusi — Tim A26-CS153

Dokumen ini memenuhi **Checklist #7 Data Science Specialist ASAH 2026**: *Mengidentifikasi dan menganalisis bersama tim masalah UMKM yang akan diselesaikan dan menjelaskan peran data dalam solusi tersebut.*

---

## 1. Profil Singkat UMKM

- **Nama UMKM**: Warung Sembako Mbak Hesti
- **Lokasi**: Jl. Kiwi V No. 42, Kel. Sidodadi, Kec. Kedaton, Bandar Lampung
- **Bidang Usaha**: Ritel sembako dan kebutuhan harian (*warung kelontong*)
- **Pengguna Utama**: **Pemilik Warung** (Bu Hesti) dan **Penjaga Warung** (anggota keluarga yang membantu operasional harian)
- **Skala Operasional**: Menangani ratusan variasi produk (terdokumentasi **325 entri kulakan** dari 18 halaman buku catatan tangan dan 5 faktur distributor resmi: *Saudaraku, Indogrosir, Indomarco, PT UBN/Unilever, PT Cipta Niaga Semesta/Mayora, PT Sinar Niaga Sejahtera/Garudafood, PT HM Sampoerna Tbk, Wings, OT, Nabati, Kobe*, dll.).

---

## 2. Identifikasi & Analisis Masalah UMKM (Hasil Diskusi Lintas Tim FS, DS, & AE)

| No | Masalah Lapangan | Akar Masalah | Bukti Nyata dari Observasi & Data UMKM | Dampak Operasional |
|---|---|---|---|---|
| **1** | **Pemantauan stok masih manual di rak** | Tidak tersedia pencatatan persediaan digital yang terstruktur; pengecekan dilakukan secara visual di rak/gudang. | Katalog terdiri dari ratusan SKU kecil lintas 10 kategori tanpa catatan jumlah stok digital. | Memakan waktu lama dan stok barang cepat laku sulit terpantau secara menyeluruh. |
| **2** | **Daftar belanja (*restock*) manual & rawan terlewat** | Tidak ada ambang batas minimum per produk; catatan harga kulakan tersebar di 18 halaman buku tulis per pemasok dengan singkatan, typo, duplikasi lintas pemasok, dan selisih hitung. | Audit `raw_katalog_umkm_aktual.csv` menemukan duplikasi lintas pemasok (*Sampoerna Mild, Shinzui, Extra Joss*), 2 item tanpa harga, serta anomali pembagian (*Penggaris, Promag, Tisu*). | Barang penting berisiko habis mendadak sebelum sempat kulakan, sementara barang tertentu terbeli berlebih (*overstock*). |
| **3** | **Informasi stok belum terpusat antara Pemilik & Penjaga Warung** | Tidak ada satu sistem bersama dengan pembagian peran dan pencatatan perubahan stok. | Penjaga warung harus menanyakan harga/stok ke pemilik; penyusutan di luar penjualan (*pecah, bocor, pemakaian keluarga*) tidak tercatat rapi. | Koordinasi operasional lambat dan data stok fisik mudah tidak sinkron. |
| **4** | **Belum tersedianya data riwayat penjualan (POS)** | Warung belum menggunakan sistem kasir (POS) sehingga transaksi penjualan harian per SKU tidak terekam. | Berdasarkan wawancara UMKM, hanya tersedia buku catatan harga kulakan dan sebagian nota pembelian pemasok. | Tim tidak dapat (dan secara etis **tidak boleh**) mengklaim *sales velocity* atau prediksi permintaan berbasis penjualan historis. |

### Kesepakatan Ruang Lingkup Solusi Tim A26-CS153
Berdasarkan akar masalah dan keterbatasan di atas, seluruh anggota tim (FS, DS, dan AE) menyepakati solusi **Aplikasi Web Responsif Pengelolaan Stok & Daftar Restock** tanpa membangun sistem POS penuh, yang menggabungkan:
1. Manajemen produk, pencatatan barang masuk/keluar, penyesuaian stok (*stock opname*), dan pembagian hak akses (**Pemilik vs Penjaga Warung**).
2. Status stok otomatis (`Normal`, `Menipis`, `Habis`, `Non-Fisik`) dan **Daftar Restock** berbasis aturan batas minimum.
3. **Analisis Data Deskriptif Persediaan** untuk mendukung prioritas belanja pemilik.
4. **Model Clustering Profil Persediaan (FastAPI)** sebagai informasi karakteristik pendukung (bukan prediksi pasti kehabisan stok).
5. **AI Assistant (Gemini API)** untuk tanya-jawab stok & daftar restock dalam bahasa sehari-hari berbasis query *read-only* ke database.

---

## 3. Peran Data dalam Solusi Tim (Alur Lintas Role)

Data berperan sebagai **tulang punggung (*single source of truth*)** yang menghubungkan seluruh komponen aplikasi:

| Komponen / Role | Peran Data | Artefak & Output Kunci | Manfaat Langsung bagi UMKM |
|---|---|---|---|
| **Data Wrangling & Standardisasi** *(DS-1)* | Mengubah catatan kulakan tangan & faktur yang tidak seragam menjadi katalog produk bersih, terdeduplikasi, tervalidasi, serta memisahkan secara tegas antara **data aktual UMKM** dan **data sintetis**. | `raw_katalog_umkm_aktual.csv`, `cleaned_katalog_umkm_wrangled.csv`, `audit_anomali_raw.csv`, `master_produk_persediaan.csv`, `DATA_DICTIONARY.md` | Pemilik memiliki katalog digital rapi lintas 10 kategori tanpa duplikasi dan pengecualian jelas bagi produk `non_fisik` (*Pulsa/Token*). |
| **Basis Data & Logika Inti Aplikasi** *(FS-2, FS-3, FS-1)* | Menyediakan *seed data* terstruktur bagi PostgreSQL (Neon) untuk menggerakkan pencarian produk, status stok deterministik, daftar restock aktif, dan audit riwayat pergerakan/penyesuaian stok sesuai RBAC. | `handoff/seed_products_postgres.json`, `handoff/seed_stock_movements_postgres.json` | Pemilik dan Penjaga Warung dapat memantau stok yang sama secara *real-time* dari handphone serta mencegah barang terlewat saat belanja. |
| **Analisis Deskriptif & Dashboard Insight** *(DS-2, FS-1)* | Mengolah data snapshot & riwayat sampel untuk menjawab 5 pertanyaan bisnis (proporsi restock, prioritas kategori/pemasok, defisit terdalam vs *overstock*, konsentrasi modal persediaan, serta pola pergerakan sampel). | `handoff/dashboard_analytics_summary.json`, `charts/fig1_*.png` s.d. `fig5_*.png` | Membantu Mbak Hesti memprioritaskan kulakan ke 4 pemasok utama (52,4% kebutuhan restock) dan menahan belanja pada 20 SKU *overstock*. |
| **Model Machine Learning Clustering** *(AE-1, DS-1, DS-2)* | Menggunakan fitur snapshot jujur (`jumlah_stok`, `batas_minimum`, `selisih_stok`, `rasio_stok_minimum`, opsional `log1p_nilai_persediaan`) untuk mengelompokkan profil kondisi persediaan melalui K-Means & Agglomerative Clustering via FastAPI. | `handoff/dataset_clustering_ready.csv`, `handoff/fastapi_clustering_sample_request.json` | Memberikan konteks kelompok karakteristik persediaan sebagai informasi pendukung tanpa menggantikan aturan batas minimum. |
| **Generative AI Assistant** *(AE-1, FS-2)* | Menjadi sumber kebenaran faktual (*ground truth*) bagi backend saat memetakan intent Gemini API ke query PostgreSQL *read-only*. | Query terparameter ke tabel `products` hasil *seeding* data bersih | Pemilik/Penjaga cukup mengetik *"Barang apa saja yang habis?"* dan memperoleh jawaban faktual yang selalu sesuai kondisi database tanpa halusinasi. |

---

## 4. Transparansi Sumber & Batasan Data

- **Data Aktual UMKM**: Daftar nama produk fisik, pemasok referensi, dan harga beli kulakan berasal dari 18 halaman buku catatan dan 5 faktur resmi Warung Sembako Mbak Hesti (dengan izin pemilik).
- **Data Sintetis Terstruktur**: Angka `jumlah_stok`, `batas_minimum`, `harga_jual`, 4 item uji `non_fisik`, dan `riwayat_pergerakan_stok` merupakan data sintetis yang dirancang mengikuti pola ritel realistis untuk keperluan pembelajaran, eksperimen model clustering, dan pengujian MVP.
- **Batasan Etis**: Seluruh hasil analisis dan model clustering disajikan secara jujur sebagai **profil kondisi persediaan snapshot**, **bukan** data penjualan kasir (POS), **bukan** laporan laba rugi aktual UMKM, dan **bukan** prediksi pasti kehabisan stok.
