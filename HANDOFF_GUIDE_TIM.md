# Panduan Penggunaan Data & Hasil Analisis untuk Tim A26-CS153

Dokumen ini menjelaskan format artefak data yang diserahkan oleh **Data Science Specialist (DS-1 & DS-2)** serta cara penggunaannya oleh **AI Full-Stack Developer (FS-1, FS-2, FS-3)** dan **Next-Gen AI Engineer (AE-1)**.

---

## 1. Inventaris Artefak Handoff (Folder `./handoff/`)

Jalankan `python 04_export_handoff_tim.py` untuk menghasilkan seluruh file handoff berikut secara otomatis:

| File di `./handoff/` | Pengguna Utama | Fungsi |
|---|---|---|
| `seed_products_postgres.csv` & `.json` | **FS-2, FS-3** | Data *seeding* awal tabel `products` di PostgreSQL (Neon): 126 produk fisik + 4 produk `non_fisik`. |
| `seed_stock_movements_postgres.json` | **FS-2, FS-3** | Data *seeding* awal tabel `stock_movements` (117 riwayat terrekonsiliasi 100% dengan saldo `products`). |
| `dashboard_analytics_summary.json` | **FS-1, FS-2** | Ringkasan KPI, distribusi kategori, prioritas pemasok restock, dan Top-10 defisit siap tampil di React.js. |
| `dataset_clustering_ready.csv` | **AE-1** | Dataset bersih khusus 126 produk `fisik` tanpa `NaN`, lengkap dengan fitur numerik siap `StandardScaler` & training. |
| `fastapi_clustering_sample_request.json` | **AE-1, FS-2, FS-3** | Kontrak *request/response* JSON FastAPI + kasus uji input tidak valid (HTTP 422) untuk Postman. |
| `../charts/fig1_*.png` s.d. `fig5_*.png` | **Seluruh Tim** | 5 grafik visualisasi siap pakai untuk README, laporan, dan slide demonstrasi. |

---

## 2. Panduan untuk Backend & Database (FS-2 & FS-3 — Express.js + PostgreSQL Neon)

### A. Seeding Tabel `products` & `stock_movements`
- Impor `seed_products_postgres.json` (atau `.csv`) ke tabel `products`.
- **Aturan Wajib pada Kolom `jenis_pengelolaan`**:
  - Jika `jenis_pengelolaan == 'non_fisik'` (`PRD-127` s.d. `PRD-130`), kolom `jumlah_stok` dan `batas_minimum` bernilai `NULL`, `status_stok = 'Non-Fisik'`, dan **WAJIB dikecualikan** dari query Daftar Restock serta panggilan ke FastAPI Clustering.
- **Aturan Deterministik Status Stok (Backend Express.js)**:
  ```js
  function computeStockStatus(jenisPengelolaan, jumlahStok, batasMinimum) {
    if (jenisPengelolaan === "non_fisik") return "Non-Fisik";
    if (jumlahStok === 0) return "Habis";
    if (jumlahStok <= batasMinimum) return "Menipis";
    return "Normal";
  }
  ```
- **Validasi RBAC pada `stock_movements`**:
  - `barang_masuk` dan `barang_keluar` boleh dicatat oleh `Pemilik Warung` dan `Penjaga Warung`.
  - `penyesuaian_stok` **hanya** diizinkan untuk `Pemilik Warung` (tolak dengan HTTP `403 Forbidden` jika diakses `Penjaga Warung`).

### B. Menyajikan Hasil Analisis Data Science (`GET /api/analytics/summary`)
- Pada tahap MVP awal, backend dapat langsung membaca `handoff/dashboard_analytics_summary.json` sebagai respons endpoint `GET /api/analytics/summary`, atau menghitung agregasi identik langsung dari PostgreSQL dengan struktur kunci JSON yang sama (`meta`, `kpi`, `by_category`, `restock_by_supplier`, `top_10_deficit`).

---

## 3. Panduan untuk Frontend (FS-1 — React.js + Vite + Tailwind CSS)

1. **Pengembangan Paralel (*Mock-First*)**:
   - Gunakan `handoff/dashboard_analytics_summary.json` langsung di frontend untuk merancang komponen Dashboard sebelum endpoint live Express.js selesai:
     - **4 KPI Cards** dari `kpi`: Total SKU Fisik (`126`), Normal (`84`), Menipis (`31`), Habis (`11`), Total Perlu Restock (`42` / `33,33%`), dan Nilai Persediaan (`Rp9.497.166`).
     - **Tabel/Grafik Kategori** dari `by_category` (urutkan berdasarkan `perlu_restock` tertinggi).
     - **Daftar Prioritas Pemasok Kulakan** dari `restock_by_supplier`.
     - **Tabel Top-10 Defisit Terdalam** dari `top_10_deficit`.
2. **Badge Sumber Data & Disclaimer (Wajib Sesuai Project Plan)**:
   - Tampilkan `meta.data_source_badge` dan `meta.disclaimer` secara kecil & jelas pada halaman Dashboard Analisis dan kartu hasil Clustering agar pengguna memahami mana data aktual dan mana data eksperimen sintetis.
3. **Graceful Degradation**:
   - Jika layanan FastAPI Clustering sedang *cold start* / gagal dihubungi, tampilkan status stok & daftar restock berbasis aturan normal tanpa memblokir halaman utama.

---

## 4. Panduan untuk Next-Gen AI Engineer (AE-1 — Clustering FastAPI & Gemini AI Assistant)

### A. Training & Serving Model Clustering (Scikit-learn → FastAPI)
1. **Gunakan `handoff/dataset_clustering_ready.csv`** (126 baris produk fisik, 0 `NaN`).
2. **Fitur Input Model (Skenario A — direkomendasikan agar kontrak API ringan & stabil)**:
   - Backend hanya perlu mengirim 2 angka mentah: `jumlah_stok` (`int >= 0`) dan `batas_minimum` (`int > 0`).
   - FastAPI menghitung sendiri 2 fitur turunan agar konsisten 100% dengan saat *training*:
     ```python
     selisih_stok = jumlah_stok - batas_minimum
     rasio_stok_minimum = round(jumlah_stok / batas_minimum, 2)
     ```
   - *(Jika tim memilih Skenario B yang menyertakan nilai persediaan, tambahkan input `harga_beli_satuan_aktual` dan hitung `log1p_nilai_persediaan = np.log1p(jumlah_stok * harga_beli_satuan_aktual)`.)*
3. **Simpan Pipeline Lengkap (Anti Train-Serving Skew)**:
   - Simpan `StandardScaler` + model clustering terbaik (`KMeans` atau `Agglomerative`—catat: untuk prediksi input baru secara *real-time* di FastAPI, `KMeans` memiliki `.predict()` bawaan; jika memilih `Agglomerative`, gunakan centroid tiap cluster sebagai *nearest-centroid classifier* saat serving!) dalam satu artefak `joblib`.
4. **Validasi Input FastAPI (Pydantic)**:
   - Tolak `jumlah_stok < 0`, `batas_minimum <= 0`, field kosong, atau tipe bukan angka dengan HTTP `422 Unprocessable Entity` (gunakan 4 skenario uji pada `fastapi_clustering_sample_request.json` di Postman).

### B. Integrasi AI Assistant (Gemini API — Read-Only via Backend)
- Selaraskan 4 intent utama dengan skema kolom `seed_products_postgres.json`:
  1. `cek_stok_produk(nama_produk)` → query `ILIKE` ke `products.nama_produk` (kembalikan `nama_produk`, `jumlah_stok`, `satuan`, `status_stok`).
  2. `daftar_produk_menipis()` → filter `jenis_pengelolaan = 'fisik' AND status_stok = 'Menipis'`.
  3. `daftar_produk_habis()` → filter `jenis_pengelolaan = 'fisik' AND status_stok = 'Habis'`.
  4. `daftar_restock(kategori?, pemasok?)` → filter `jenis_pengelolaan = 'fisik' AND status_stok IN ('Habis', 'Menipis')`, diurutkan dari `Habis` lalu `selisih_stok` paling negatif.
- **Aturan Keamanan**: Gemini API hanya menghasilkan intent & parameter JSON; eksekusi query tetap dilakukan secara *read-only* dan tervalidasi oleh backend Express.js.
