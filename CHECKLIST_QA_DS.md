# Checklist Verifikasi & QA Akhir Data Science — Tim A26-CS153

Dokumen ini merupakan panduan pemeriksaan ketepatan data dan hasil analisis sebelum digunakan dalam solusi akhir (sesuai **Project Plan Bagian F.2 & F.6, hal. 43–46 & 53**).

---

## 1. Verifikasi Otomatis (15 Kasus Uji via `05_qa_verifikasi_akhir.py`)

Jalankan seluruh alur dari awal hingga verifikasi akhir secara berurutan di terminal VS Code:

```powershell
python 01_data_wrangling.py
python 02_eda_analisis_bisnis.py
python 03_visualisasi_temuan.py
python 04_export_handoff_tim.py
python 05_qa_verifikasi_akhir.py
```

Cakupan 15 pengujian otomatis (`QA-01` s.d. `QA-15`):
- **Kejujuran & Integritas Data (`QA-01`–`QA-06`)**: Pemisahan sumber aktual vs sintetis, ketiadaan kolom proksi `kelas_perputaran_abc`, keunikan ID, 0 *missing value* pada 126 SKU fisik, pengecualian 4 produk `non_fisik`, batas nilai numerik valid, ketepatan 5 rumus turunan (`selisih_stok`, `rasio_stok_minimum`, `margin_rp`, `margin_persen`, `nilai_persediaan`), serta 100% kepatuhan aturan `status_stok`.
- **Konsistensi Riwayat & RBAC (`QA-07`–`QA-08`)**: Saldo berjalan 117 baris tanpa stok negatif, 100% `penyesuaian_stok` oleh `Pemilik Warung`, dan saldo akhir 30 SKU sampel cocok 100% dengan `master_produk_persediaan.csv`.
- **Rekonsiliasi Lintas Artefak Solusi Akhir (`QA-09`–`QA-15`)**: Kelengkapan bukti wrangling (`cleaned_katalog_umkm_wrangled.csv` & `audit_anomali_raw.csv`), kesesuaian 100% antara `dashboard_analytics_summary.json` dan master CSV, keberadaan badge sumber & *disclaimer*, kesiapan `dataset_clustering_ready.csv` (0 `NaN`), validitas JSON seed PostgreSQL, kontrak & 4 kasus uji error 422 FastAPI, serta keberadaan 5 grafik PNG di `./charts/`.

Hasil pengujian otomatis akan langsung tersimpan pada **`laporan_hasil_pengujian_ds.csv`** (format 8 kolom sesuai Project Plan hal. 53) yang siap disalin ke **Google Sheets / GitHub Projects** tim.

---

## 2. Verifikasi Manual & Validasi Lintas Tim (Sign-Off Sebelum Demonstrasi)

| No | Item Pemeriksaan Manual | Penanggung Jawab | Kriteria Lulus |
|---|---|---|---|
| **M-1** | **Konfirmasi 4 Temuan Catatan Tangan ke Mbak Hesti**:<br>1. `PRD-002` Minyak Goreng Hal 17 (`14850` vs `4850`)<br>2. `RAW-095` vs `RAW-324` Marlboro Motion (`20200` vs faktur `26200`)<br>3. `RAW-047` Penggaris pjg & `RAW-051` Promag (selisih pembagian asli)<br>4. Kesesuaian satuan eceran & pengelompokan 10 kategori | DS-1 & DS-2 | Pemilik warung mengonfirmasi/mengoreksi nilai catatan asli; perubahan dicatat pada `catatan_validasi`. |
| **M-2** | **Uji Parity Dashboard Web vs Notebook Python**:<br>Bandingkan angka KPI yang tampil di Frontend React.js (`126` SKU fisik, `84` Normal, `31` Menipis, `11` Habis, `42` Restock, `Rp9.497.166`) terhadap output `02_eda_analisis_bisnis.py`. | DS-2, FS-1, FS-2 | Seluruh angka dan label kategori pada UI web identik 100% dengan output Python tanpa pembulatan/perubahan tak semestinya. |
| **M-3** | **Uji Konsistensi Preprocessing & Evaluasi Clustering**:<br>Jalankan `validate_and_cluster_experiment.py` dan bandingkan output model langsung di Python vs response endpoint FastAPI untuk 4 sampel produk di `fastapi_clustering_sample_request.json`. | AE-1 & DS-1 | Label cluster dari FastAPI identik 100% dengan pemanggilan model langsung; tabel perbandingan *Silhouette Score*, *Davies-Bouldin Index*, dan stabilitas *random seed* tercantum di README. |
| **M-4** | **Audit Kepatuhan Etika & Batasan pada README & UI**:<br>Pastikan tidak ada klaim *sales velocity*, *prediksi pasti kehabisan stok*, *data POS aktual*, atau *laporan laba rugi UMKM* di UI, AI Assistant, maupun README. | DS-1, DS-2, AE-1 | Seluruh halaman analisis, badge cluster, dan dokumentasi mencantumkan sumber data serta batasan secara jujur dan transparan. |
