"""
Tahap 4 Checklist Tech-Stack ASAH: Visualisasi Temuan & Penyajian Insight Bisnis
Capstone Project Asah 2026 - Tim A26-CS153 (Warung Sembako Mbak Hesti)

Input  : master_produk_persediaan.csv, riwayat_pergerakan_stok_sintetis.csv
Output : Folder ./charts/ berisi 5 grafik PNG resolusi tinggi siap masuk README, Notebook, & Slide Presentasi

Cara menjalankan:
    python -m pip install matplotlib pandas numpy
    python 03_visualisasi_temuan.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

BASE_DIR = Path(__file__).resolve().parent
MASTER_PATH = BASE_DIR / "master_produk_persediaan.csv"
MOV_PATH = BASE_DIR / "riwayat_pergerakan_stok_sintetis.csv"
CHART_DIR = BASE_DIR / "charts"
CHART_DIR.mkdir(exist_ok=True)

FOOTER = "Sumber: Katalog & harga beli aktual Warung Sembako Mbak Hesti; angka stok & riwayat sintetis terstruktur (Tim A26-CS153)."

# Warna konsisten & mudah dibedakan (colorblind-friendly)
COLOR_NORMAL = "#2E7D32"   # Hijau tua
COLOR_MENIPIS = "#F59E0B"  # Kuning/Oranye
COLOR_HABIS = "#DC2626"    # Merah
COLOR_PRIMARY = "#1D4ED8"  # Biru
COLOR_ACCENT = "#0F766E"   # Teal

plt.rcParams["figure.dpi"] = 140
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def save_fig(fig, filename: str):
    fig.text(0.01, 0.01, FOOTER, fontsize=7.5, color="#555555", style="italic")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    out = CHART_DIR / filename
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Tersimpan: {out}")


def generate_all_charts():
    master = pd.read_csv(MASTER_PATH)
    mov = pd.read_csv(MOV_PATH)
    mov["tanggal_dt"] = pd.to_datetime(mov["tanggal"])
    fisik = master[master["jenis_pengelolaan"] == "fisik"].copy()

    # =========================================================================
    # FIG 1 (PB-1): Komposisi Status Stok Fisik
    # =========================================================================
    counts = fisik["status_stok"].value_counts().reindex(["Normal", "Menipis", "Habis"], fill_value=0)
    colors = [COLOR_NORMAL, COLOR_MENIPIS, COLOR_HABIS]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    wedges, texts, autotexts = ax1.pie(
        counts.values,
        labels=counts.index,
        autopct=lambda p: f"{p:.1f}%\n({int(round(p * len(fisik) / 100))} SKU)",
        startangle=90,
        colors=colors,
        wedgeprops={"width": 0.45, "edgecolor": "white"},
        textprops={"fontsize": 9},
    )
    for at in autotexts:
        at.set_color("white")
        at.set_fontweight("bold")
    ax1.set_title("Proporsi Status Stok (126 SKU Fisik)", fontsize=11, fontweight="bold")

    bars = ax2.bar(counts.index, counts.values, color=colors, width=0.55)
    for b in bars:
        ax2.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 1.5,
            f"{int(b.get_height())} SKU",
            ha="center",
            fontweight="bold",
            fontsize=9.5,
        )
    ax2.set_ylim(0, counts.max() * 1.18)
    ax2.set_ylabel("Jumlah Produk (SKU)")
    ax2.set_title("42 SKU (33,3%) Masuk Daftar Restock Aktif", fontsize=11, fontweight="bold")
    fig.suptitle("PB-1: Ringkasan Kondisi Ketersediaan Persediaan Warung", fontsize=13, fontweight="bold", y=1.02)
    save_fig(fig, "fig1_status_persediaan.png")

    # =========================================================================
    # FIG 2 (PB-2): Status Stok per Kategori & Top Pemasok Restock
    # =========================================================================
    ct = pd.crosstab(fisik["kategori"], fisik["status_stok"]).reindex(
        columns=["Habis", "Menipis", "Normal"], fill_value=0
    )
    ct["Perlu_Restock"] = ct["Habis"] + ct["Menipis"]
    ct = ct.sort_values("Perlu_Restock", ascending=True)

    restock = fisik[fisik["status_stok"].isin(["Habis", "Menipis"])]
    sup = restock["pemasok_referensi"].value_counts().head(8).sort_values(ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    y = np.arange(len(ct))
    ax1.barh(y, ct["Habis"], color=COLOR_HABIS, label="Habis")
    ax1.barh(y, ct["Menipis"], left=ct["Habis"], color=COLOR_MENIPIS, label="Menipis")
    ax1.barh(y, ct["Normal"], left=ct["Habis"] + ct["Menipis"], color=COLOR_NORMAL, alpha=0.85, label="Normal")
    ax1.set_yticks(y)
    ax1.set_yticklabels(ct.index, fontsize=8.5)
    ax1.set_xlabel("Jumlah Produk (SKU)")
    ax1.set_title("Distribusi Status Stok per Kategori", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower right", frameon=False, fontsize=8.5)

    bars2 = ax2.barh(sup.index, sup.values, color=COLOR_PRIMARY, alpha=0.9)
    for b in bars2:
        ax2.text(b.get_width() + 0.15, b.get_y() + b.get_height() / 2, f"{int(b.get_width())} SKU", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0, sup.max() + 1.5)
    ax2.set_xlabel("Jumlah SKU Perlu Restock (Habis + Menipis)")
    ax2.set_title("Top-8 Pemasok Prioritas Belanja Kulakan", fontsize=11, fontweight="bold")
    fig.suptitle("PB-2: Prioritas Kategori & Pemasok dalam Penyusunan Daftar Restock", fontsize=13, fontweight="bold", y=1.02)
    save_fig(fig, "fig2_restock_per_kategori_pemasok.png")

    # =========================================================================
    # FIG 3 (PB-3): Top-10 Defisit Terdalam vs Top-10 Overstock
    # =========================================================================
    top_def = fisik.sort_values(["selisih_stok", "rasio_stok_minimum"]).head(10).sort_values("selisih_stok", ascending=False)
    top_ovr = fisik.sort_values(["rasio_stok_minimum", "selisih_stok"], ascending=False).head(10).sort_values("rasio_stok_minimum", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0))
    b1 = ax1.barh(top_def["nama_produk"], top_def["selisih_stok"], color=COLOR_HABIS, alpha=0.9)
    for bar, (_, row) in zip(b1, top_def.iterrows()):
        ax1.text(
            bar.get_width() - 0.4,
            bar.get_y() + bar.get_height() / 2,
            f"{int(row['selisih_stok'])} ({row['status_stok']})",
            va="center",
            ha="right",
            color="#222222",
            fontsize=8,
            fontweight="bold",
        )
    ax1.set_xlim(top_def["selisih_stok"].min() * 1.48, 1)
    ax1.axvline(0, color="#333333", linewidth=0.8)
    ax1.set_xlabel("Selisih Stok terhadap Batas Minimum (Unit)")
    ax1.set_title("Top-10 Produk Defisit Terdalam (Prioritas Restock)", fontsize=10.5, fontweight="bold")
    ax1.tick_params(axis="y", labelsize=8.5)

    b2 = ax2.barh(top_ovr["nama_produk"], top_ovr["rasio_stok_minimum"], color=COLOR_ACCENT, alpha=0.9)
    for bar, (_, row) in zip(b2, top_ovr.iterrows()):
        ax2.text(
            bar.get_width() + 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"{row['rasio_stok_minimum']:.2f}x (stok {int(row['jumlah_stok'])})",
            va="center",
            fontsize=8,
            fontweight="bold",
        )
    ax2.axvline(1.0, color=COLOR_MENIPIS, linestyle="--", linewidth=1, label="Batas Minimum (1.0x)")
    ax2.set_xlim(0, top_ovr["rasio_stok_minimum"].max() + 1.5)
    ax2.set_xlabel("Rasio Stok terhadap Batas Minimum (Kali)")
    ax2.set_title("Top-10 Produk Surplus / Indikasi Overstock", fontsize=10.5, fontweight="bold")
    ax2.tick_params(axis="y", labelsize=8.5)
    ax2.legend(loc="lower right", frameon=False, fontsize=8)
    fig.suptitle("PB-3: Perbandingan Produk Defisit Kritis vs Penumpukan Stok", fontsize=13, fontweight="bold", y=1.02)
    save_fig(fig, "fig3_defisit_vs_overstock.png")

    # =========================================================================
    # FIG 4 (PB-4): Pareto Nilai Modal Persediaan per Kategori
    # =========================================================================
    val_cat = fisik.groupby("kategori")["nilai_persediaan"].sum().sort_values(ascending=False)
    cum_pct = val_cat.cumsum() / val_cat.sum() * 100

    fig, ax1 = plt.subplots(figsize=(11, 5.0))
    x = np.arange(len(val_cat))
    bars = ax1.bar(x, val_cat.values / 1e6, color=COLOR_PRIMARY, alpha=0.88, width=0.6)
    for b, v in zip(bars, val_cat.values):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.06, f"Rp{v/1e6:.2f} jt", ha="center", fontsize=8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(val_cat.index, rotation=28, ha="right", fontsize=8.5)
    ax1.set_ylabel("Nilai Modal Persediaan (Juta Rupiah)", color=COLOR_PRIMARY)
    ax1.set_ylim(0, val_cat.max() / 1e6 * 1.2)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, cum_pct.values, color=COLOR_HABIS, marker="o", linewidth=2, label="Kontribusi Kumulatif (%)")
    ax2.axhline(80, color="#666666", linestyle="--", linewidth=1, label="Garis Acuan 80%")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Kontribusi Kumulatif (%)", color=COLOR_HABIS)
    ax2.legend(loc="center right", frameon=False, fontsize=8.5)

    ax1.set_title("PB-4: Konsentrasi Nilai Persediaan per Kategori (Total Rp9,50 Juta | Top-3 = 64,3%)", fontsize=12, fontweight="bold")
    save_fig(fig, "fig4_pareto_nilai_persediaan.png")

    # =========================================================================
    # FIG 5 (PB-5): Pergerakan Stok Sampel (30 SKU, 01-27 Nov 2026)
    # =========================================================================
    keluar = mov[mov["jenis_pergerakan"] == "barang_keluar"].copy()
    keluar["tipe_hari"] = np.where(keluar["tanggal_dt"].dt.dayofweek >= 5, "Akhir Pekan\n(Sabtu-Minggu)", "Hari Kerja\n(Senin-Jumat)")
    daily_out = keluar.groupby("tanggal_dt")["jumlah"].sum()
    hari_mean = keluar.groupby("tipe_hari")["jumlah"].mean()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.8, 1]})
    ax1.plot(daily_out.index, daily_out.values, marker="o", color=COLOR_PRIMARY, linewidth=1.8)
    ax1.fill_between(daily_out.index, daily_out.values, alpha=0.12, color=COLOR_PRIMARY)
    ax1.set_title("Tren Total Barang Keluar Harian (30 SKU Sampel)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Total Unit Keluar")
    ax1.tick_params(axis="x", rotation=30, labelsize=8)

    b_hari = ax2.bar(hari_mean.index, hari_mean.values, color=[COLOR_MENIPIS, COLOR_ACCENT], width=0.5)
    for b in b_hari:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.12, f"{b.get_height():.2f} unit", ha="center", fontweight="bold", fontsize=9.5)
    ax2.set_ylim(0, hari_mean.max() * 1.25)
    ax2.set_ylabel("Rata-rata Unit per Pencatatan Keluar")
    ax2.set_title("Hari Kerja vs Akhir Pekan", fontsize=10.5, fontweight="bold")

    fig.suptitle("PB-5: Dinamika Barang Keluar Sampel (Bukan Data POS Penuh)", fontsize=12.5, fontweight="bold", y=1.02)
    save_fig(fig, "fig5_pergerakan_stok_sampel.png")

    print("\nSeluruh 5 grafik visualisasi selesai dibuat di folder ./charts/")


if __name__ == "__main__":
    generate_all_charts()
