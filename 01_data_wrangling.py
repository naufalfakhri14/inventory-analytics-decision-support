"""
Tahap 2 Checklist Tech-Stack ASAH: Data Wrangling (Gathering, Assessing, Cleaning)
Capstone Project Asah 2026 - Tim A26-CS153 (Warung Sembako Mbak Hesti)

Input  : raw_katalog_umkm_aktual.csv, master_produk_persediaan.csv, riwayat_pergerakan_stok_sintetis.csv
Output : cleaned_katalog_umkm_wrangled.csv, audit_anomali_raw.csv (laporan hasil cleaning)

Cara menjalankan:
    python 01_data_wrangling.py
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "raw_katalog_umkm_aktual.csv"
MASTER_PATH = BASE_DIR / "master_produk_persediaan.csv"
MOV_PATH = BASE_DIR / "riwayat_pergerakan_stok_sintetis.csv"

OUT_CLEAN_RAW = BASE_DIR / "cleaned_katalog_umkm_wrangled.csv"
OUT_AUDIT = BASE_DIR / "audit_anomali_raw.csv"


# ============================================================================
# TAHAP 1: GATHERING DATA
# ============================================================================
def gather_data():
    print("=" * 74)
    print("TAHAP 1: GATHERING DATA")
    print("=" * 74)

    raw_df = pd.read_csv(RAW_PATH)
    master_df = pd.read_csv(MASTER_PATH)
    mov_df = pd.read_csv(MOV_PATH)

    print(f"1. raw_katalog_umkm_aktual.csv          : {raw_df.shape[0]} baris x {raw_df.shape[1]} kolom")
    print(f"2. master_produk_persediaan.csv         : {master_df.shape[0]} baris x {master_df.shape[1]} kolom")
    print(f"3. riwayat_pergerakan_stok_sintetis.csv : {mov_df.shape[0]} baris x {mov_df.shape[1]} kolom")
    print("\nDistribusi Sumber Dokumen pada Data Mentah (Aktual UMKM):")
    print(raw_df["sumber_dokumen"].value_counts().to_string())
    return raw_df, master_df, mov_df


# ============================================================================
# TAHAP 2: ASSESSING DATA
# ============================================================================
def assess_data(raw_df: pd.DataFrame, master_df: pd.DataFrame, mov_df: pd.DataFrame):
    print("\n" + "=" * 74)
    print("TAHAP 2: ASSESSING DATA (AUDIT KUALITAS DATA)")
    print("=" * 74)

    # 2A. Audit Data Mentah (raw_katalog_umkm_aktual.csv)
    print("\n[2A] Missing Values pada raw_katalog_umkm_aktual.csv:")
    print(raw_df.isna().sum().to_string())

    print("\n[2A] Cek Tipe Data Kolom Kunci Raw:")
    print(raw_df[["isi_kemasan_raw", "harga_kemasan_raw", "harga_satuan_raw"]].dtypes.to_string())

    # Cek nilai isi_kemasan_raw yang bercampur teks & angka
    mixed_isi = raw_df["isi_kemasan_raw"].dropna().astype(str)
    non_numeric_isi = mixed_isi[~mixed_isi.str.match(r"^\d+(\.\d+)?$")]
    print(f"\n[2A] Baris dengan isi_kemasan_raw bercampur teks satuan: {len(non_numeric_isi)} baris")
    if len(non_numeric_isi) > 0:
        print("     Contoh:", non_numeric_isi.unique()[:10].tolist())

    # Cek baris tanpa harga sama sekali
    no_price = raw_df[raw_df["harga_kemasan_raw"].isna() & raw_df["harga_satuan_raw"].isna()]
    print(f"[2A] Baris tanpa harga kemasan maupun harga satuan    : {len(no_price)} baris")
    if len(no_price) > 0:
        print(no_price[["raw_id", "pemasok_raw", "nama_barang_raw"]].to_string(index=False))

    # Cek potensi duplikat nama (case-insensitive)
    norm_names = raw_df["nama_barang_raw"].astype(str).str.strip().str.lower()
    dup_names = raw_df[norm_names.duplicated(keep=False)]
    print(f"\n[2A] Baris dengan indikasi duplikasi nama persis (lintas pemasok): {len(dup_names)} baris")
    if len(dup_names) > 0:
        print(
            dup_names[["raw_id", "pemasok_raw", "nama_barang_raw", "harga_kemasan_raw", "harga_satuan_raw"]]
            .head(10)
            .to_string(index=False)
        )

    # 2B. Audit Master & Riwayat Pergerakan
    print("\n[2B] Audit Master Produk Persediaan:")
    print("     Duplikat product_id      :", master_df["product_id"].duplicated().sum())
    print("     Produk fisik vs non-fisik:", master_df["jenis_pengelolaan"].value_counts().to_dict())
    print("     Missing value pada produk fisik saja:")
    fisik = master_df[master_df["jenis_pengelolaan"] == "fisik"]
    fisik_missing = fisik.isna().sum()
    fisik_missing = fisik_missing[fisik_missing > 0]
    if len(fisik_missing) > 0:
        print(fisik_missing.to_string())
    else:
        print("     Tidak ada missing value pada kolom operasional fisik.")

    print("\n[2C] Audit Riwayat Pergerakan Stok:")
    print("     Duplikat movement_id     :", mov_df["movement_id"].duplicated().sum())
    print("     Tipe kolom tanggal (awal):", mov_df["tanggal"].dtype, "(perlu konversi ke datetime)")
    print("     Jenis pergerakan         :", mov_df["jenis_pergerakan"].value_counts().to_dict())


# ============================================================================
# TAHAP 3: CLEANING DATA
# ============================================================================
def parse_isi_kemasan(val):
    """Memisahkan nilai numerik dan satuan teks dari isi_kemasan_raw (mis. '6 psg' -> (6.0, 'psg'))."""
    if pd.isna(val):
        return np.nan, "tidak_tercatat"
    text = str(val).strip().lower()
    match = re.match(r"^(\d+(?:\.\d+)?)\s*(.*)$", text)
    if not match:
        return np.nan, text
    qty = float(match.group(1))
    unit = match.group(2).strip() or "pcs_atau_unit"
    return qty, unit


def standardize_product_name(name: str) -> str:
    """Membersihkan spasi berlebih, memperbaiki typo umum, dan menyeragamkan singkatan."""
    text = re.sub(r"\s+", " ", str(name).strip())
    replacements = {
        r"\bPengapus\b": "Penghapus",
        r"\bCarter\b": "Cutter",
        r"\bSwalow\b": "Swallow",
        r"\bExtrajos\b": "Extra Joss",
        r"\bextra jos\b": "Extra Joss",
        r"\bSinzui\b": "Shinzui",
        r"\bLifboy\b": "Lifebuoy",
        r"\bMalboro\b": "Marlboro",
        r"\bSamp mild\b": "Sampoerna A Mild",
        r"\bMadu tj\b": "Madu TJ",
        r"\bkcl\b": "Kecil",
        r"\bbsr\b": "Besar",
        r"(?<!\d\s)\bgr\b": "Goreng",
        r"\brbs\b": "Rebus",
    }
    for pattern, repl in replacements.items():
        text = re.sub(pattern, repl, text, flags=re.IGNORECASE)
    return text


def clean_data(raw_df: pd.DataFrame, master_df: pd.DataFrame, mov_df: pd.DataFrame):
    print("\n" + "=" * 74)
    print("TAHAP 3: CLEANING DATA")
    print("=" * 74)

    df = raw_df.copy()

    # 1. Pembersihan teks & standardisasi nama/pemasok
    df["pemasok_clean"] = df["pemasok_raw"].astype(str).str.strip()
    df["nama_barang_clean"] = df["nama_barang_raw"].apply(standardize_product_name)
    df["kunci_dedup"] = df["nama_barang_clean"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True)

    # 2. Parsing isi_kemasan_raw -> numerik + satuan
    parsed = df["isi_kemasan_raw"].apply(parse_isi_kemasan)
    df["isi_kemasan_num"] = [p[0] for p in parsed]
    df["satuan_kemasan_raw"] = [p[1] for p in parsed]

    # 3. Karantina baris tanpa harga sama sekali (bukan dihapus diam-diam)
    mask_no_price = df["harga_kemasan_raw"].isna() & df["harga_satuan_raw"].isna()
    quarantined = df[mask_no_price].copy()
    quarantined["alasan_audit"] = "Harga kemasan & harga satuan kosong di buku catatan"
    df = df[~mask_no_price].copy()

    # 4. Imputasi kalkulatif & deteksi anomali hitung (harga_kemasan / isi_kemasan vs harga_satuan_raw)
    df["harga_satuan_hitung"] = np.where(
        df["harga_kemasan_raw"].notna() & df["isi_kemasan_num"].notna() & (df["isi_kemasan_num"] > 0),
        np.round(df["harga_kemasan_raw"] / df["isi_kemasan_num"], 2),
        np.nan,
    )

    # Deteksi selisih > 5% antara tulisan tangan harga_satuan_raw vs hasil pembagian matematis
    df["selisih_hitung_pct"] = np.where(
        df["harga_satuan_raw"].notna() & df["harga_satuan_hitung"].notna() & (df["harga_satuan_hitung"] > 0),
        np.round(
            np.abs(df["harga_satuan_raw"] - df["harga_satuan_hitung"]) / df["harga_satuan_hitung"] * 100,
            2,
        ),
        0.0,
    )
    anomalies = df[df["selisih_hitung_pct"] > 5.0].copy()
    anomalies["alasan_audit"] = "Selisih >5% antara harga_satuan_raw dan harga_kemasan_raw / isi_kemasan_num"

    # Tetapkan harga_satuan_final dengan prioritas:
    # (a) Faktur/Kredit Nota -> gunakan harga_satuan_raw
    # (b) Jika anomali pembagian atau harga_satuan_raw kosong -> gunakan harga_satuan_hitung
    # (c) Fallback -> harga_satuan_raw atau harga_kemasan_raw (jika 1 unit)
    df["harga_satuan_final"] = np.where(
        df["sumber_dokumen"].isin(["Faktur Distributor", "Kredit Nota"]),
        df["harga_satuan_raw"],
        np.where(
            (df["selisih_hitung_pct"] > 5.0) | df["harga_satuan_raw"].isna(),
            df["harga_satuan_hitung"].fillna(df["harga_kemasan_raw"]),
            df["harga_satuan_raw"],
        ),
    )

    # 5. Deduplikasi lintas pemasok/dokumen dengan aturan prioritas jelas:
    # Prioritas 1: Faktur Distributor (dokumen resmi terbaru)
    # Prioritas 2: Buku Catatan Kulakan (ambil harga satuan terendah jika lintas pemasok)
    priority_map = {"Faktur Distributor": 1, "Buku Catatan Kulakan": 2, "Kredit Nota": 3}
    df["prioritas_sumber"] = df["sumber_dokumen"].map(priority_map).fillna(9)
    before_dedup = len(df)
    df = (
        df.sort_values(["kunci_dedup", "prioritas_sumber", "harga_satuan_final"])
        .drop_duplicates(subset=["kunci_dedup"], keep="first")
        .sort_values("raw_id")
        .reset_index(drop=True)
    )
    removed_dups = before_dedup - len(df)

    # Simpan log audit & hasil cleaning raw
    audit_df = pd.concat([quarantined, anomalies], ignore_index=True)
    audit_cols = [
        "raw_id", "sumber_dokumen", "pemasok_raw", "nama_barang_raw",
        "isi_kemasan_raw", "harga_kemasan_raw", "harga_satuan_raw", "alasan_audit"
    ]
    audit_df[audit_cols].to_csv(OUT_AUDIT, index=False)
    df.drop(columns=["kunci_dedup", "prioritas_sumber"]).to_csv(OUT_CLEAN_RAW, index=False)

    # 6. Cleaning & Verifikasi Tipe Data pada Master & Riwayat Pergerakan
    mov_clean = mov_df.copy()
    mov_clean["timestamp"] = pd.to_datetime(mov_clean["tanggal"] + " " + mov_clean["waktu"])

    fisik = master_df[master_df["jenis_pengelolaan"] == "fisik"].copy()
    assert (fisik["jumlah_stok"] >= 0).all()
    assert (fisik["selisih_stok"] == fisik["jumlah_stok"] - fisik["batas_minimum"]).all()
    assert (fisik["nilai_persediaan"] == fisik["jumlah_stok"] * fisik["harga_beli_satuan_aktual"]).all()

    print(f"1. Baris raw awal                             : {len(raw_df)}")
    print(f"2. Baris dikarantina (tanpa harga)            : {len(quarantined)} (dicatat di {OUT_AUDIT.name})")
    print(f"3. Anomali hitung asli terdeteksi & dikoreksi : {len(anomalies)} (dicatat di {OUT_AUDIT.name})")
    print(f"4. Duplikat lintas pemasok/dokumen dihapus    : {removed_dups}")
    print(f"5. Baris katalog raw bersih siap pakai        : {len(df)} (disimpan ke {OUT_CLEAN_RAW.name})")
    print(f"6. Master produk siap EDA & Clustering        : {len(master_df)} ({len(fisik)} fisik + {len(master_df)-len(fisik)} non-fisik)")
    print(f"7. Riwayat pergerakan terkonversi datetime    : {len(mov_clean)} baris ({mov_clean['timestamp'].min()} s.d. {mov_clean['timestamp'].max()})")
    print("\nDATA WRANGLING SELESAI & TERVERIFIKASI!")


if __name__ == "__main__":
    raw, master, mov = gather_data()
    assess_data(raw, master, mov)
    clean_data(raw, master, mov)
