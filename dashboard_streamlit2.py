"""
Tahap 8 Checklist Tech-Stack ASAH: Dasbor Interaktif Persediaan Warung Sembako Mbak Hesti
Capstone Project Asah 2026 - Tim A26-CS153

Teknologi: Streamlit + Plotly + Pandas + NumPy
Cara menjalankan:
    python -m pip install -r requirements_dashboard.txt
    python -m streamlit run dashboard_inventory_enterprise.py
"""

from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
import json
from html import escape
from textwrap import wrap
from contextlib import contextmanager
from urllib.parse import urlsplit
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MASTER_PATH = BASE_DIR / "master_produk_persediaan.csv"
MOV_PATH = BASE_DIR / "riwayat_pergerakan_stok_sintetis.csv"

REQUIRED_MASTER_COLS = [
    "product_id",
    "nama_produk",
    "kategori",
    "satuan",
    "pemasok_referensi",
    "jenis_pengelolaan",
    "harga_beli_satuan_aktual",
    "harga_jual",
    "batas_minimum",
    "jumlah_stok",
]

REQUIRED_MOV_COLS = [
    "movement_id",
    "tanggal",
    "product_id",
    "nama_produk",
    "jenis_pergerakan",
    "jumlah",
    "stok_sebelum",
    "stok_sesudah",
    "pengguna",
    "peran_pengguna",
]

COLOR_MAP = {
    "Normal": "#16836D",
    "Menipis": "#D39A32",
    "Habis": "#C65050",
    "Non-Fisik": "#64748B",
}

st.set_page_config(
    page_title="Dashboard Persediaan — Warung Sembako Mbak Hesti (A26-CS153)",
    layout="wide",
    initial_sidebar_state="expanded",
)


def validate_and_enrich_master(df: pd.DataFrame) -> pd.DataFrame:
    """Memvalidasi skema master produk & menghitung ulang kolom turunan + aturan status stok."""
    missing = [c for c in REQUIRED_MASTER_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan pada file master: {missing}")

    out = df.copy()
    out["jenis_pengelolaan"] = out["jenis_pengelolaan"].astype(str).str.strip().str.lower()

    for col in ["harga_beli_satuan_aktual", "harga_jual", "batas_minimum", "jumlah_stok"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    fisik_mask = out["jenis_pengelolaan"] == "fisik"
    if fisik_mask.sum() == 0:
        raise ValueError("Tidak ditemukan baris dengan jenis_pengelolaan == 'fisik'.")

    if out.loc[fisik_mask, ["jumlah_stok", "batas_minimum"]].isna().any().any():
        raise ValueError("Stok dan batas minimum produk fisik wajib berupa angka.")
    if (out.loc[fisik_mask, "jumlah_stok"] < 0).any():
        raise ValueError("Terdapat nilai jumlah_stok negatif pada produk fisik.")
    if (out.loc[fisik_mask, "batas_minimum"] <= 0).any():
        raise ValueError("Terdapat nilai batas_minimum <= 0 pada produk fisik.")

    # Hitung ulang seluruh fitur turunan secara konsisten (anti inkonsistensi saat upload/API)
    out["selisih_stok"] = np.where(fisik_mask, out["jumlah_stok"] - out["batas_minimum"], np.nan)
    out["rasio_stok_minimum"] = np.where(
        fisik_mask, np.round(out["jumlah_stok"] / out["batas_minimum"], 2), np.nan
    )
    out["margin_rp"] = np.where(
        fisik_mask & out["harga_beli_satuan_aktual"].notna(),
        out["harga_jual"] - out["harga_beli_satuan_aktual"],
        np.nan,
    )
    out["margin_persen"] = np.where(
        fisik_mask & out["harga_beli_satuan_aktual"].gt(0),
        np.round(out["margin_rp"] / out["harga_beli_satuan_aktual"] * 100, 2),
        np.nan,
    )
    out["nilai_persediaan"] = np.where(
        fisik_mask & out["harga_beli_satuan_aktual"].notna(),
        out["jumlah_stok"] * out["harga_beli_satuan_aktual"],
        np.nan,
    )

    def _status(row):
        if row["jenis_pengelolaan"] != "fisik":
            return "Non-Fisik"
        if pd.isna(row["jumlah_stok"]) or pd.isna(row["batas_minimum"]):
            return "Normal"
        if row["jumlah_stok"] == 0:
            return "Habis"
        return "Menipis" if row["jumlah_stok"] <= row["batas_minimum"] else "Normal"

    out["status_stok"] = out.apply(_status, axis=1)
    if "sumber_data_produk" not in out.columns:
        out["sumber_data_produk"] = "data_eksternal_diunggah"
    if "catatan_validasi" not in out.columns:
        out["catatan_validasi"] = ""
    return out


def validate_movements(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_MOV_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan pada file riwayat: {missing}")
    out = df.copy()
    out["tanggal_dt"] = pd.to_datetime(out["tanggal"], errors="coerce")
    if out["tanggal_dt"].isna().any():
        raise ValueError("Format kolom tanggal pada riwayat tidak valid (gunakan YYYY-MM-DD).")
    for col in ["jumlah", "stok_sebelum", "stok_sesudah"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if out[["jumlah", "stok_sebelum", "stok_sesudah"]].isna().any().any():
        raise ValueError("Jumlah dan saldo stok pada riwayat wajib berupa angka.")
    if "keterangan" not in out.columns:
        out["keterangan"] = ""
    return out


@st.cache_data
def load_default_data():
    master = validate_and_enrich_master(pd.read_csv(MASTER_PATH))
    mov = validate_movements(pd.read_csv(MOV_PATH))
    return master, mov


def fetch_from_url(url: str, bearer_token: str = "") -> pd.DataFrame:
    """Mengambil data dari URL CSV publik (GitHub/Google Sheets) atau REST API JSON Express.js."""
    url_clean = url.strip()
    if urlsplit(url_clean).scheme not in ("http", "https"):
        raise ValueError("Gunakan URL HTTP atau HTTPS.")
    headers = {"User-Agent": "A26-CS153-Dashboard/1.0"}
    if bearer_token.strip():
        headers["Authorization"] = f"Bearer {bearer_token.strip()}"

    req = Request(url_clean, headers=headers)
    try:
        with urlopen(req, timeout=10) as resp:
            content_type = resp.headers.get("Content-Type", "").lower()
            raw_bytes = resp.read()
    except (HTTPError, URLError, TimeoutError) as exc:
        raise ConnectionError(f"Gagal mengakses sumber data ({exc})") from exc

    text = raw_bytes.decode("utf-8-sig")
    if "json" in content_type or text.lstrip().startswith(("[", "{")):
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            # Mendukung struktur umum Express.js: { data: [...] } atau { products: [...] }
            for key in ("data", "products", "items", "results"):
                if isinstance(parsed.get(key), list):
                    parsed = parsed[key]
                    break
        if not isinstance(parsed, list):
            raise ValueError("Format JSON API harus berupa array objek produk atau objek dengan key 'data'.")
        return pd.DataFrame(parsed)

    from io import StringIO
    return pd.read_csv(StringIO(text))


def format_rp(val: float) -> str:
    return "—" if pd.isna(val) else f"Rp{int(round(val)):,}".replace(",", ".")


NAVY, TEAL, AMBER, RED, MUTED = "#172C45", "#16836D", "#A76B0C", "#B94046", "#506176"
# Palet kategorikal: bukan kode status. Warna status tetap memakai COLOR_MAP.
PALETTE = ["#3566A8", "#258C86", "#B77C30", "#8064A2", "#C35F69",
           "#4E889E", "#718D45", "#B26F9A", "#8B7867", "#5362A2",
           "#BB824E", "#467B68"]


def category_colors(values):
    """Pemetaan dari katalog penuh agar warna kategori stabil saat filter berubah."""
    return {name: PALETTE[i % len(PALETTE)]
            for i, name in enumerate(sorted(set(values.dropna().astype(str))))}


@contextmanager
def panel():
    """Native container, with fallback for older Streamlit releases."""
    try:
        container = st.container(border=True)
    except TypeError:
        container = st.container()
    with container:
        st.markdown('<span class="panel-anchor" aria-hidden="true"></span>', unsafe_allow_html=True)
        yield


def wrap_label(value, width=20):
    return "<br>".join(escape(part) for part in wrap(str(value), width=width))


def apply_style():
    st.markdown("""
    <style>
    :root {--ink:#172C45; --muted:#506176; --line:#DCE3EC; --surface:#FFFFFF; --canvas:#F1F4F8;}
    html {font-size:17px;}
    .stApp {background:var(--canvas); color:var(--ink);}
    .block-container {max-width:1760px; padding:3.25rem 1.65rem 1.5rem;}
    [data-testid="stHeader"] {background:rgba(241,244,248,.96);}
    [data-testid="stSidebar"] {background:#14283F; border-right:1px solid #14283F;}
    [data-testid="stSidebar"] > div:first-child {padding-top:1.5rem;}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
    [data-testid="stSidebar"] .stCaption p {color:#CBD8E6 !important;}
    [data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 {color:#FFFFFF !important;}
    [data-testid="stSidebar"] label p {color:#E7EEF7 !important; font-size:15px !important;}
    [data-testid="stSidebar"] [role="radiogroup"] {gap:5px;}
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {
        border-radius:5px; padding:10px 12px; margin:0; width:100%; background:#14283F; cursor:pointer;}
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover {background:#223D59;}
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
        background:#2A4867; box-shadow:inset 3px 0 #87B4E4;}
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {color:white !important; font-weight:700;}
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:focus-within {outline:2px solid #87B4E4;}
    [data-testid="stSidebar"] details, [data-testid="stSidebar"] [data-testid="stExpander"] {border-color:#3D5269;}
    [data-testid="stSidebar"] summary {color:#E7EEF7 !important;}
    [data-testid="stSidebar"] summary svg {color:#E7EEF7 !important;}
    [data-testid="stSidebar"] input {color:#172C45;}
    [data-testid="stSidebar"] button {color:#172C45;}
    .brand {padding:5px 3px 18px; border-bottom:1px solid #3D5269; margin-bottom:10px;}
    .brand-name {font-size:23px; font-weight:750; color:white; line-height:1.2; letter-spacing:-.5px;}
    .brand-sub {font-size:14px; color:#C0D1E3; margin-top:8px; line-height:1.45;}
    .nav-label {color:#A9BDD2; font-size:12px; font-weight:700; letter-spacing:.07em; margin:12px 0 3px;}
    h1,h2,h3 {color:var(--ink) !important; letter-spacing:-.022em;}
    h1 {font-size:36px !important; font-weight:750 !important; line-height:1.15;}
    h2 {font-size:25px !important; font-weight:700 !important;}
    h3 {font-size:20px !important; font-weight:700 !important; padding-top:0 !important;}
    [data-testid="stCaptionContainer"] p,.stCaption p {color:var(--muted) !important; font-size:14px !important; line-height:1.45;}
    [data-testid="stWidgetLabel"] p {font-size:15px !important; font-weight:600;}
    [data-baseweb="select"] {font-size:15px;}
    [data-baseweb="input"] input {font-size:15px;}
    .page-header {padding:0 0 12px; border-bottom:1px solid var(--line); margin-bottom:5px;}
    .page-path {font-size:13px; color:var(--muted); margin-bottom:9px;}
    .page-header h1 {margin:0 0 7px; padding:0;}
    .page-header p {font-size:16px; color:var(--muted); line-height:1.45; margin:0;}
    .data-strip {font-size:13px; color:#40536A; padding:9px 12px; border:1px solid var(--line); border-radius:5px; background:#E8EEF5; line-height:1.5;}
    .kpi {min-height:112px; border:1px solid var(--line); border-radius:7px; padding:14px 16px; background:white; box-sizing:border-box;}
    .kpi-label {font-size:15px; font-weight:600; color:#40536A; line-height:1.3;}
    .kpi-value {font-size:clamp(24px,2.05vw,36px); color:var(--accent); font-weight:750; letter-spacing:-.035em; line-height:1.18; margin:8px 0 5px; font-variant-numeric:tabular-nums; overflow-wrap:anywhere;}
    .kpi-note {font-size:13px; color:var(--muted); line-height:1.4;}
    [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] .panel-anchor),
    [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > .element-container .panel-anchor) {background:#FFFFFF; border-radius:7px;}
    [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .panel-anchor),
    [data-testid="stVerticalBlock"]:has(> .element-container .panel-anchor) {background:white; border-radius:7px; padding:14px;}
    [data-testid="stElementContainer"]:has(.panel-anchor),.element-container:has(.panel-anchor) {display:none;}
    .insight {padding:3px 0 4px 12px; border-left:3px solid var(--accent); min-height:72px;}
    .insight-label {font-size:14px; color:#40536A; font-weight:600;}
    .insight-value {font-size:23px; color:var(--accent); font-weight:750; margin:4px 0;}
    .insight-note {font-size:14px; color:#506176; line-height:1.45;}
    .status-list {display:grid; gap:16px; padding:65px 0 8px;}
    .status-row {display:flex; align-items:center; gap:8px; font-size:14px; color:#40536A;}
    .status-dot {width:10px;height:10px;flex-shrink:0;border-radius:2px;}
    .status-number {font-weight:700; color:#172C45; margin-left:auto; white-space:nowrap;}
    .status-share {font-size:12px; color:#506176; min-width:44px; text-align:right;}
    [data-testid="stDataFrame"] {border:1px solid var(--line);border-radius:5px;overflow:hidden;}
    @media(max-width:900px) {.block-container {padding:3rem .85rem 1rem;} h1 {font-size:29px !important;} .kpi {min-height:100px;}}
    </style>
    """, unsafe_allow_html=True)


def kpi(col, label, value, note, accent=NAVY):
    col.markdown(f'<div class="kpi" style="--accent:{accent}">'
                 f'<div class="kpi-label">{escape(str(label))}</div>'
                 f'<div class="kpi-value">{escape(str(value))}</div>'
                 f'<div class="kpi-note">{escape(str(note))}</div></div>', unsafe_allow_html=True)


def plot(fig, height=380, legend=False, **kwargs):
    fig.update_layout(template="plotly_white", height=height,
                      paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
                      font=dict(family="Arial, sans-serif", size=15, color=NAVY),
                      margin=dict(l=8, r=26, t=39 if legend else 12, b=15),
                      showlegend=legend, bargap=.28,
                      legend=dict(orientation="h", y=1.03, x=0, yanchor="bottom", font=dict(size=13)),
                      hoverlabel=dict(bgcolor="#FFFFFF", font_color=NAVY, font_size=14),
                      separators=",.", **kwargs)
    fig.update_xaxes(showline=False, gridcolor="#E1E7EF", automargin=True, zeroline=False,
                     tickfont=dict(size=13), title_font=dict(size=14))
    fig.update_yaxes(showline=False, gridcolor="#E1E7EF", automargin=True, zeroline=False,
                     tickfont=dict(size=13), title_font=dict(size=14))
    st.plotly_chart(fig, use_container_width=True, theme=None,
                    config={"displayModeBar": False, "responsive": True})


def ranked_bar(d, metric, axis_title, fmt, hover_columns):
    """Warna unik untuk setiap batang (maksimal 10 produk per grafik)."""
    d = d.copy()
    # ID menghindari penggabungan dua SKU dengan nama produk sama pada sumbu.
    labels = d["nama_produk"].astype(str)
    duplicate = labels.duplicated(keep=False)
    labels = labels.where(~duplicate, labels + " · " + d["product_id"].astype(str))
    custom = d[hover_columns].to_numpy()
    hover = "%{y}<br>" + axis_title + ": %{x:" + fmt + "}"
    for i, col in enumerate(hover_columns):
        hover += "<br>" + {"status_stok":"Status", "satuan":"Satuan", "kategori":"Kategori", "jumlah_stok":"Stok", "batas_minimum":"Minimum"}.get(col,col) + ": %{customdata[" + str(i) + "]}"
    fig = go.Figure(go.Bar(x=d[metric], y=labels, orientation="h",
                           marker_color=[PALETTE[i % len(PALETTE)] for i in range(len(d))],
                           text=d[metric], texttemplate="%{text:" + fmt + "}" + ("x" if metric=="rasio_stok_minimum" else ""),
                           textposition="outside", cliponaxis=False, customdata=custom,
                           hovertemplate=hover+"<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=labels.tolist(), showgrid=False,
                     tickmode="array", tickvals=labels.tolist(), ticktext=[wrap_label(x, 25) for x in labels])
    fig.update_xaxes(title=axis_title, range=[0, float(d[metric].max())*1.22],
                     ticksuffix="x" if metric=="rasio_stok_minimum" else "")
    return fig


def section(title, note=None):
    st.markdown(f"### {title}")
    if note:
        st.caption(note)


def table(data, columns=None, height=350):
    labels = {"product_id":"ID Produk", "nama_produk":"Produk", "kategori":"Kategori",
              "pemasok_referensi":"Pemasok", "satuan":"Satuan", "jumlah_stok":"Stok",
              "batas_minimum":"Minimum", "selisih_stok":"Selisih Stok", "rasio_stok_minimum":"Rasio Stok",
              "status_stok":"Status", "harga_beli_satuan_aktual":"Harga Beli", "harga_jual":"Harga Jual",
              "nilai_persediaan":"Nilai Persediaan", "defisit":"Kebutuhan Minimum", "biaya":"Est. Biaya",
              "movement_id":"ID Catatan", "tanggal":"Tanggal", "jumlah":"Jumlah", "stok_sebelum":"Stok Awal",
              "stok_sesudah":"Stok Akhir", "pengguna":"Pengguna", "peran_pengguna":"Peran", "keterangan":"Keterangan",
              "catatan_validasi":"Catatan Validasi", "sumber_data_produk":"Sumber Katalog",
              "jenis_pengelolaan":"Pengelolaan", "margin_rp":"Selisih Harga", "margin_persen":"Markup (%)"}
    d = data if columns is None else data[columns]
    config = {c: st.column_config.NumberColumn(labels[c], format="Rp %.0f")
              for c in ["harga_beli_satuan_aktual", "harga_jual", "nilai_persediaan", "biaya", "margin_rp"] if c in d}
    if "rasio_stok_minimum" in d:
        config["rasio_stok_minimum"] = st.column_config.NumberColumn("Rasio Stok", format="%.2f x")
    for c in d.columns:
        if c in labels and c not in config:
            config[c] = labels[c]
    st.dataframe(d, column_config=config, use_container_width=True, hide_index=True, height=height)


def load_sources():
    # File lokal tetap menjadi fallback sebagaimana implementasi awal.
    try:
        default_master, default_mov = load_default_data()
    except Exception as exc:
        st.error(f"Dataset lokal tidak dapat dimuat: {exc}")
        st.stop()
    master, mov = default_master, default_mov
    source, movement_source = "Dataset lokal", "Riwayat sampel lokal (sintetis)"
    with st.sidebar.expander("Sumber & pembaruan data", expanded=False):
        mode = st.radio("Sumber master produk", ["Dataset lokal", "Unggah CSV", "API / CSV online"])
        if mode == "Unggah CSV":
            st.download_button("Unduh template CSV", default_master.to_csv(index=False).encode("utf-8"),
                               "template_master_produk_persediaan.csv", "text/csv")
            uploaded_master = st.file_uploader("Master produk", type=["csv"], key="upload_master")
            uploaded_mov = st.file_uploader("Riwayat stok (opsional)", type=["csv"], key="upload_mov")
            if uploaded_master is not None:
                try:
                    master = validate_and_enrich_master(pd.read_csv(uploaded_master))
                    source = f"CSV: {uploaded_master.name}"
                    st.success("Master produk berhasil dimuat.")
                except Exception as exc:
                    st.error(f"Master tidak valid: {exc}. Menggunakan dataset lokal.")
            if uploaded_mov is not None:
                try:
                    mov = validate_movements(pd.read_csv(uploaded_mov))
                    movement_source = f"CSV: {uploaded_mov.name} (status data belum diverifikasi)"
                except Exception as exc:
                    st.error(f"Riwayat tidak valid: {exc}. Menggunakan riwayat lokal.")
        elif mode == "API / CSV online":
            url = st.text_input("URL sumber data", placeholder="https://...")
            token = st.text_input("Bearer token (opsional)", type="password")
            refresh = st.button("Muat / segarkan data", use_container_width=True)
            if url.strip() and (refresh or st.session_state.get("remote_url") != url.strip()):
                # Clear cached data on failure so the fallback label remains accurate.
                st.session_state.pop("remote_master_df", None)
                st.session_state.pop("remote_url", None)
                try:
                    st.session_state["remote_master_df"] = validate_and_enrich_master(fetch_from_url(url, token))
                    st.session_state["remote_url"] = url.strip()
                    st.success("Data eksternal berhasil dimuat.")
                except Exception as exc:
                    st.error(f"Koneksi gagal: {exc}. Menggunakan dataset lokal.")
            if url.strip() and st.session_state.get("remote_url") == url.strip() and "remote_master_df" in st.session_state:
                master = st.session_state["remote_master_df"]
                source = "API / CSV eksternal"
    return master, mov, source, movement_source


FILTER_KEYS = ("filter_preset", "filter_products", "filter_categories", "filter_status",
               "filter_suppliers", "filter_sources", "filter_price_enabled", "filter_price", "filter_threshold", "filter_search")


def clear_filters():
    for key in FILTER_KEYS:
        st.session_state.pop(key, None)


def apply_filters(fisik, show=True):
    # Keep values available across pages, including the independent movement page.
    for key in FILTER_KEYS:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
    if not show:
        return fisik.copy(), "Semua produk fisik", st.session_state.get("filter_threshold", 3.0)
    a,b,c,d = st.columns([1.15,1,1.2,1])
    preset = a.selectbox("Skenario", ["Semua produk fisik", "Prioritas restock", "Stok kritis (≤ 0,25x)",
                                       "Indikasi overstock", "Harga beli ≥ Rp15.000"], key="filter_preset")
    products = sorted(fisik["nama_produk"].dropna().astype(str).unique().tolist(), key=str.casefold)
    selected_products = b.multiselect(
        "Produk", products, placeholder="Semua produk", key="filter_products",
        help="Buka daftar atau ketik nama produk untuk mencari. Pilih satu atau beberapa produk. Kosong berarti semua.",
    )
    cats = sorted(fisik["kategori"].dropna().unique().tolist())
    categories = c.multiselect("Kategori", cats, placeholder="Semua kategori", key="filter_categories")
    statuses = d.multiselect("Status stok", ["Habis", "Menipis", "Normal"], placeholder="Semua status", key="filter_status")
    a,b = st.columns([5,1])
    with a:
        with st.expander("Filter lanjutan", expanded=False):
            c,d = st.columns(2)
            suppliers = c.multiselect("Pemasok", sorted(fisik["pemasok_referensi"].dropna().unique().tolist()), placeholder="Semua pemasok", key="filter_suppliers")
            sources = d.multiselect("Sumber katalog", sorted(fisik["sumber_data_produk"].dropna().unique().tolist()), placeholder="Semua sumber", key="filter_sources")
            c,d = st.columns(2)
            prices = fisik["harga_beli_satuan_aktual"].dropna()
            price_range = None
            if not prices.empty and float(prices.min()) < float(prices.max()):
                if c.checkbox("Aktifkan filter harga beli", value=False, key="filter_price_enabled"):
                    lo, hi = float(prices.min()), float(prices.max())
                    price_range = c.slider("Harga beli (Rp)", lo, hi, (lo, hi), key="filter_price")
                    c.caption("Filter harga aktif hanya mencakup produk dengan harga beli tersedia.")
            threshold = d.slider("Ambang overstock (rasio)", 2.0, 4.5, 3.0, 0.25, key="filter_threshold")
            st.caption("Indikasi overstock menggunakan rasio stok terhadap batas minimum, bukan analisis permintaan.")
    b.button("Reset filter", on_click=clear_filters, use_container_width=True)
    f = fisik.copy()
    for col, selected in [("kategori", categories), ("status_stok", statuses), ("pemasok_referensi", suppliers), ("sumber_data_produk", sources)]:
        if selected:
            f = f[f[col].isin(selected)]
    if price_range is not None:
        f = f[f["harga_beli_satuan_aktual"].between(*price_range)]
    if selected_products:
        f = f[f["nama_produk"].astype(str).isin(selected_products)]
    if preset == "Prioritas restock":
        f = f[f["status_stok"].isin(["Habis", "Menipis"])]
    elif preset == "Stok kritis (≤ 0,25x)":
        f = f[f["rasio_stok_minimum"] <= .25]
    elif preset == "Indikasi overstock":
        f = f[f["rasio_stok_minimum"] >= threshold]
    elif preset == "Harga beli ≥ Rp15.000":
        f = f[f["harga_beli_satuan_aktual"] >= 15000]
    return f.copy(), preset, threshold


def portfolio_summary(f, threshold):
    f = f.copy()
    f["defisit"] = (f["batas_minimum"] - f["jumlah_stok"]).clip(lower=0)
    f["biaya"] = (f["defisit"] * f["harga_beli_satuan_aktual"]).where(f["defisit"] > 0, 0)
    restock = (f[f["status_stok"].isin(["Habis", "Menipis"])]
               .assign(_priority=lambda d: d["status_stok"].map({"Habis": 0, "Menipis": 1}))
               .sort_values(["_priority", "selisih_stok", "rasio_stok_minimum"]).drop(columns="_priority"))
    over = f[f["rasio_stok_minimum"] >= threshold].copy()
    normal = int(f["status_stok"].eq("Normal").sum())
    habis = int(f["status_stok"].eq("Habis").sum())
    menipis = int(f["status_stok"].eq("Menipis").sum())
    return f, restock, over, normal, habis, menipis


def insight(col, label, value, note, accent=NAVY):
    col.markdown(f'<div class="insight" style="--accent:{accent}">'
                 f'<div class="insight-label">{escape(str(label))}</div>'
                 f'<div class="insight-value">{escape(str(value))}</div>'
                 f'<div class="insight-note">{escape(str(note))}</div></div>', unsafe_allow_html=True)


def overview(f, restock, over, normal, habis, menipis, threshold, cat_colors):
    n = len(f)
    total_value = f["nilai_persediaan"].sum(min_count=1)
    deficit_cost = f["biaya"].sum(min_count=1)
    missing_cost = int(f["harga_beli_satuan_aktual"].isna().sum())
    c = st.columns(4)
    kpi(c[0], "Total SKU fisik", f"{n:,}", f"{normal} normal ({normal/n:.1%})", NAVY)
    kpi(c[1], "Perlu perhatian", f"{len(restock)} SKU", f"{len(restock)/n:.1%} · {habis} habis", RED if len(restock) else TEAL)
    kpi(c[2], "Nilai persediaan", format_rp(total_value), "Stok × harga beli tersedia", NAVY)
    kpi(c[3], "Estimasi biaya restock", format_rp(deficit_cost), "Hingga batas minimum", NAVY)
    if missing_cost:
        st.warning(f"{missing_cost} SKU tanpa harga beli. Nilai dan biaya hanya mencakup data harga tersedia.")
    a,b = st.columns([1,1.5])
    d = (restock.assign(kategori=restock["kategori"].fillna("Tanpa kategori").astype(str))
         .groupby("kategori").size().sort_values(ascending=False).reset_index(name="SKU"))
    chart_height = max(295, min(len(d), 8)*29+50)
    with a:
        with panel():
            section("Kondisi persediaan", "Komposisi seluruh SKU fisik pada filter aktif.")
            left,right = st.columns([1.25,1])
            counts = pd.DataFrame({"Status":["Normal","Menipis","Habis"],"SKU":[normal,menipis,habis]})
            with left:
                fig=px.pie(counts,names="Status",values="SKU",hole=.75,color="Status",color_discrete_map=COLOR_MAP)
                fig.update_traces(textinfo="none",sort=False,marker=dict(line=dict(color="white",width=2)))
                fig.add_annotation(text=f"<b>{normal/n:.1%}</b><br>Normal",x=.5,y=.5,showarrow=False,font=dict(size=17,color=NAVY))
                plot(fig,height=chart_height)
            rows = ''.join(f'<div class="status-row"><span class="status-dot" style="background:{COLOR_MAP[status]}"></span>{status}<span class="status-number">{count}</span><span class="status-share">{count/n:.1%}</span></div>' for status,count in zip(counts["Status"],counts["SKU"]))
            right.markdown(f'<div class="status-list">{rows}</div>',unsafe_allow_html=True)
    with b:
        with panel():
            section("Prioritas restock per kategori", "Jumlah SKU habis dan menipis · maksimal 8 kategori.")
            if d.empty:
                st.success("Tidak ada SKU habis atau menipis pada filter ini.")
            else:
                top = d.head(8).sort_values("SKU")
                fig=go.Figure(go.Bar(x=top["SKU"],y=top["kategori"],orientation="h",
                         marker_color=[cat_colors.get(k,MUTED) for k in top["kategori"]],text=top["SKU"],textposition="outside",cliponaxis=False,
                         hovertemplate="%{y}<br>%{x} SKU perlu perhatian<extra></extra>"))
                fig.update_yaxes(categoryorder="array",categoryarray=top["kategori"].tolist(),showgrid=False)
                fig.update_xaxes(title="Jumlah SKU",range=[0,max(1,float(top["SKU"].max())*1.22)],dtick=1 if top["SKU"].max()<8 else None)
                plot(fig,height=chart_height)
    with panel():
        section("Temuan utama dan tindak lanjut")
        a,b,c=st.columns(3)
        insight(a,"Stok habis",f"{habis} SKU","Periksa pemasok dan kebutuhan belanja." if habis else "Tidak ada produk habis.",RED if habis else TEAL)
        insight(b,"Stok menipis",f"{menipis} SKU","Evaluasi pembelian hingga batas minimum." if menipis else "Tidak ada produk menipis.",AMBER if menipis else TEAL)
        insight(c,"Indikasi overstock",f"{len(over)} SKU",f"Tinjau pembelian ulang (rasio ≥ {threshold:g}x)." if len(over) else "Tidak ada indikasi overstock.")
        if not d.empty:
            lead=d.iloc[0]
            st.markdown(f"Kategori dengan SKU perlu perhatian terbanyak: **{escape(str(lead['kategori']))}** ({int(lead['SKU'])} SKU; {lead['SKU']/len(restock):.1%} dari seluruh SKU habis/menipis).")
        st.caption("Tindakan berbasis batas minimum; bukan rekomendasi pembelian optimal atau prediksi kehabisan stok.")
    with panel():
        section("Status stok per kategori", "Distribusi lengkap berdasarkan status persediaan.")
        full=f.assign(kategori=f["kategori"].fillna("Tanpa kategori").astype(str))
        grouped=full.groupby(["kategori","status_stok"]).size().reset_index(name="SKU")
        order=full.assign(r=full["status_stok"].isin(["Habis","Menipis"])).groupby("kategori")["r"].sum().sort_values().index.tolist()
        fig=px.bar(grouped,x="SKU",y="kategori",color="status_stok",orientation="h",barmode="stack",color_discrete_map=COLOR_MAP,
                   category_orders={"kategori":order,"status_stok":["Habis","Menipis","Normal"]},labels={"kategori":"","status_stok":"Status"})
        fig.update_yaxes(categoryorder="array",categoryarray=order,showgrid=False)
        plot(fig,height=max(290,len(order)*29+95),legend=True)
    with panel():
        section("Prioritas pemasok", "Jumlah SKU habis atau menipis berdasarkan pemasok referensi.")
        if restock.empty:
            st.info("Tidak ada pemasok prioritas pada filter ini.")
        else:
            d=restock.assign(pemasok_referensi=restock["pemasok_referensi"].fillna("Tidak diketahui")).groupby("pemasok_referensi").size().sort_values().reset_index(name="SKU")
            fig=go.Figure(go.Bar(x=d["SKU"],y=d["pemasok_referensi"],orientation="h",text=d["SKU"],marker_color=[PALETTE[i%len(PALETTE)] for i in range(len(d))],textposition="outside",cliponaxis=False))
            fig.update_yaxes(categoryorder="array",categoryarray=d["pemasok_referensi"].tolist(),showgrid=False)
            fig.update_xaxes(title="Jumlah SKU",range=[0,max(1,float(d["SKU"].max())*1.22)])
            plot(fig,height=max(250,len(d)*30+75))


def restock_view(restock, over, threshold):
    a,b,c,d=st.columns(4)
    kpi(a,"Stok habis",f"{int(restock['status_stok'].eq('Habis').sum())} SKU","Prioritas pemeriksaan",RED)
    kpi(b,"Stok menipis",f"{int(restock['status_stok'].eq('Menipis').sum())} SKU","Termasuk stok tepat di minimum",AMBER)
    kpi(c,"Biaya restock minimum",format_rp(restock["biaya"].sum(min_count=1) if len(restock) else 0),"Harga beli tersedia")
    kpi(d,"Indikasi overstock",f"{len(over)} SKU",f"Rasio ≥ {threshold:g}x")
    if restock["biaya"].isna().any():
        st.warning("Sebagian estimasi biaya belum tersedia karena harga beli kosong.")
    section("Daftar prioritas restock", "Urutan: habis, menipis, lalu selisih stok terdalam. SKU tepat di minimum tetap dipantau meski defisitnya nol.")
    if restock.empty:
        st.success("Tidak ada SKU yang perlu restock pada filter aktif.")
    else:
        cols=["nama_produk","status_stok","jumlah_stok","batas_minimum","defisit","satuan","biaya","pemasok_referensi","kategori","product_id","harga_beli_satuan_aktual","selisih_stok","rasio_stok_minimum"]
        table(restock,cols,380)
        st.download_button("Unduh daftar restock (.csv)",restock[cols].to_csv(index=False).encode("utf-8-sig"),"daftar_restock_warung_mbak_hesti.csv","text/csv")
    a,b=st.columns(2)
    with a:
        with panel():
            section("10 defisit stok terbesar", "Hanya SKU di bawah batas minimum; satuan asli dapat berbeda antar produk.")
            d=restock[restock["defisit"]>0].nlargest(10,"defisit").sort_values("defisit")
            if d.empty:
                st.info("Tidak terdapat defisit stok positif.")
            else:
                fig = ranked_bar(d, "defisit", "Kebutuhan minimum", ",.0f", ["status_stok", "satuan", "kategori"])
                plot(fig, height=max(350, len(d)*38+80))
    with b:
        with panel():
            section("10 indikasi overstock tertinggi", f"Rasio stok terhadap batas minimum ≥ {threshold:g}x.")
            d=over.nlargest(10,"rasio_stok_minimum").sort_values("rasio_stok_minimum")
            if d.empty:
                st.info("Tidak ada indikasi overstock.")
            else:
                fig = ranked_bar(d, "rasio_stok_minimum", "Rasio stok", ".2f", ["jumlah_stok", "batas_minimum", "kategori"])
                plot(fig, height=max(350, len(d)*38+80))
    if not over.empty:
        with st.expander("Lihat seluruh produk terindikasi overstock"):
            table(over.sort_values("rasio_stok_minimum",ascending=False),["nama_produk","kategori","jumlah_stok","batas_minimum","rasio_stok_minimum","nilai_persediaan","pemasok_referensi"])


def capital_view(f, over, threshold, cat_colors):
    total=f["nilai_persediaan"].sum(min_count=1)
    over_value=over["nilai_persediaan"].sum(min_count=1) if not over.empty else 0
    c=st.columns(3)
    kpi(c[0],"Nilai persediaan",format_rp(total),"Berdasarkan harga beli tersedia")
    kpi(c[1],"Nilai stok terindikasi overstock",format_rp(over_value),f"{len(over)} SKU · ambang {threshold:g}x",AMBER)
    share=f"{over_value/total:.1%}" if pd.notna(total) and total>0 and pd.notna(over_value) else "—"
    kpi(c[2],"Porsi modal pada indikasi overstock",share,"Nilai seluruh stok pada SKU terindikasi, bukan hanya kelebihan",TEAL)
    st.caption(f"Median rasio stok: {f['rasio_stok_minimum'].median():.2f}x. Nilai persediaan bukan pendapatan maupun laba aktual.")
    with panel():
        section("Konsentrasi nilai persediaan", "Analisis Pareto untuk melihat kategori yang menyerap modal terbesar.")
        d=f.groupby("kategori",dropna=False)["nilai_persediaan"].sum(min_count=1).dropna().sort_values(ascending=False).reset_index()
        if d.empty or d["nilai_persediaan"].sum()<=0:
            st.info("Nilai persediaan positif tidak tersedia untuk analisis Pareto.")
        else:
            d["kumulatif"] = (d["nilai_persediaan"].cumsum()/d["nilai_persediaan"].sum()*100).clip(upper=100)
            # Batang = kategori; garis = kontribusi kumulatif (0–100%).
            fig = go.Figure([
                go.Bar(x=d["kategori"], y=d["nilai_persediaan"], name="Nilai persediaan",
                       marker_color=[cat_colors.get(str(k), MUTED) for k in d["kategori"]],
                       hovertemplate="%{x}<br>Rp %{y:,.0f}<extra></extra>"),
                go.Scatter(x=d["kategori"], y=d["kumulatif"], name="Kontribusi kumulatif",
                           yaxis="y2", mode="lines+markers", line=dict(color=NAVY,width=2.8),
                           marker=dict(size=7), hovertemplate="%{x}<br>%{y:.1f}%<extra></extra>")])
            fig.update_xaxes(tickmode="array", tickvals=d["kategori"].tolist(),
                             ticktext=[wrap_label(k, 18) for k in d["kategori"]], tickangle=0, showgrid=False)
            fig.update_yaxes(tickprefix="Rp ", title="Nilai persediaan", rangemode="tozero")
            plot(fig, height=420, legend=True, yaxis2=dict(title="Kumulatif", overlaying="y", side="right",
                 range=[0,100], tickmode="array", tickvals=[0,20,40,60,80,100], ticksuffix="%", showgrid=False))
            top3 = d.head(3)
            share3 = top3["nilai_persediaan"].sum() / d["nilai_persediaan"].sum()
            st.markdown(f"**{top3.iloc[0]['kategori']}** memiliki nilai persediaan terbesar, sebesar **{format_rp(top3.iloc[0]['nilai_persediaan'])}**. "
                        f"{len(top3)} kategori teratas mencakup **{share3:.1%}** dari nilai persediaan pada filter aktif.")
    with panel():
        section("Posisi stok dan nilai modal per produk", "Warna = kategori; lingkaran = normal, berlian = menipis, silang = habis. Ukuran titik mengikuti harga beli. Garis putus-putus menandai minimum dan ambang overstock.")
        d=f.dropna(subset=["nilai_persediaan","rasio_stok_minimum","harga_beli_satuan_aktual"])
        d=d[d["harga_beli_satuan_aktual"]>=0]
        if d.empty:
            st.info("Data nilai produk tidak tersedia.")
        else:
            # Satu legenda per kategori; status tetap dibedakan melalui bentuk titik.
            fig = go.Figure()
            d = d.assign(kategori=d["kategori"].fillna("Tanpa kategori").astype(str))
            symbols = {"Normal":"circle", "Menipis":"diamond", "Habis":"x"}
            price_max = d["harga_beli_satuan_aktual"].max()
            for category, group in d.groupby("kategori", sort=True):
                size = 8 + 15 * np.sqrt(group["harga_beli_satuan_aktual"] / price_max) if price_max > 0 else 10
                fig.add_trace(go.Scatter(
                    x=group["rasio_stok_minimum"], y=group["nilai_persediaan"],
                    name=category, mode="markers", text=group["nama_produk"],
                    marker=dict(color=cat_colors.get(category, MUTED), size=size,
                                symbol=group["status_stok"].map(symbols), opacity=.8),
                    customdata=group[["status_stok","jumlah_stok","batas_minimum","harga_beli_satuan_aktual"]].to_numpy(),
                    hovertemplate="<b>%{text}</b><br>Rasio: %{x:.2f}x<br>Nilai: Rp %{y:,.0f}<br>Status: %{customdata[0]}<br>Stok: %{customdata[1]}<br>Minimum: %{customdata[2]}<br>Harga beli: Rp %{customdata[3]:,.0f}<extra>%{fullData.name}</extra>"))
            fig.update_xaxes(title="Rasio stok / minimum")
            fig.update_yaxes(title="Nilai persediaan")
            fig.add_vline(x=1,line_dash="dash",line_color=AMBER)
            fig.add_vline(x=threshold,line_dash="dash",line_color=MUTED)
            fig.update_xaxes(ticksuffix="x")
            fig.update_yaxes(tickprefix="Rp ")
            plot(fig,height=440,legend=True)


def movement_view(mov, source, movement_source):
    section("Riwayat pergerakan stok", "Analisis sampel dengan filter tanggal dan produk tersendiri; tidak mengikuti filter snapshot persediaan.")
    st.caption(f"Sumber: {movement_source} · {len(mov)} catatan · {mov['product_id'].nunique()} SKU unik. Barang keluar bukan data penjualan POS lengkap.")
    if source!="Dataset lokal" or not movement_source.startswith("Riwayat sampel lokal"):
        st.warning("Master dan riwayat dapat berasal dari sumber berbeda. Kesesuaian saldo belum diverifikasi; jangan menganggap keduanya telah direkonsiliasi.")
    if mov.empty:
        st.info("Riwayat pergerakan kosong.")
        return
    a,b=st.columns(2)
    start,end=mov["tanggal_dt"].min().date(),mov["tanggal_dt"].max().date()
    dates=a.date_input("Periode pengamatan",value=(start,end),min_value=start,max_value=end)
    chosen=b.selectbox("Produk sampel",["Semua produk"]+sorted(mov["nama_produk"].dropna().unique().tolist()))
    m=mov.copy()
    if isinstance(dates,(tuple,list)):
        if len(dates)==2:
            m=m[m["tanggal_dt"].dt.date.between(dates[0],dates[1])]
        else:
            st.info("Pilih tanggal awal dan akhir untuk menerapkan filter periode.")
    if chosen!="Semua produk":
        m=m[m["nama_produk"]==chosen]
    a,b,c=st.columns(3)
    kpi(a,"Catatan pergerakan",len(m),"Dalam periode terpilih")
    kpi(b,"SKU tercatat",m["product_id"].nunique(),"Produk sampel unik",TEAL)
    kpi(c,"Penyesuaian stok",int(m["jenis_pergerakan"].eq("penyesuaian_stok").sum()),"Jumlah catatan koreksi",AMBER)
    a,b=st.columns([1.6,1])
    with a:
        with panel():
            section("Tren barang masuk dan keluar", "Total jumlah tercatat per hari; satuan antarproduk dapat berbeda.")
            d=m[m["jenis_pergerakan"].isin(["barang_masuk","barang_keluar"])].assign(hari=lambda x:x["tanggal_dt"].dt.normalize()).groupby(["hari","jenis_pergerakan"])["jumlah"].sum().reset_index()
            if d.empty:
                st.info("Tidak ada catatan masuk atau keluar.")
            else:
                d["Jenis"]=d["jenis_pergerakan"].map({"barang_masuk":"Barang masuk","barang_keluar":"Barang keluar"})
                fig=px.line(d,x="hari",y="jumlah",color="Jenis",markers=True,color_discrete_map={"Barang masuk":TEAL,"Barang keluar":NAVY},labels={"hari":"Tanggal","jumlah":"Jumlah tercatat"})
                plot(fig,height=335,legend=True)
    with b:
        with panel():
            section("Barang keluar menurut tipe hari", "Rata-rata jumlah per pencatatan, bukan rata-rata penjualan harian.")
            d=m[m["jenis_pergerakan"].eq("barang_keluar")].copy()
            if d.empty:
                st.info("Tidak ada catatan barang keluar.")
            else:
                d["Tipe hari"]=np.where(d["tanggal_dt"].dt.dayofweek>=5,"Akhir pekan","Hari kerja")
                d=d.groupby("Tipe hari")["jumlah"].mean().reset_index()
                fig=px.bar(d,x="Tipe hari",y="jumlah",text="jumlah",color="Tipe hari",color_discrete_map={"Hari kerja":"#3566A8","Akhir pekan":"#258C86"},labels={"jumlah":"Rata-rata jumlah"})
                fig.update_traces(texttemplate="%{text:.2f}",textposition="outside",cliponaxis=False)
                plot(fig,height=335)
    section("Audit penyesuaian stok", "Tabel jejak koreksi beserta peran pencatat. Tampilan ini tidak menerapkan otorisasi RBAC.")
    d=m[m["jenis_pergerakan"].eq("penyesuaian_stok")]
    if d.empty:
        st.info("Tidak ada penyesuaian stok dalam filter ini.")
    else:
        table(d,["movement_id","tanggal","nama_produk","jumlah","stok_sebelum","stok_sesudah","pengguna","peran_pengguna","keterangan"])


def catalog_view(f, non_fisik, source):
    section("Katalog produk fisik", "Data terfilter beserta atribut persediaan. Kolom harga dan stok mempertahankan satuan asli.")
    cols=["nama_produk","kategori","status_stok","jumlah_stok","batas_minimum","satuan","harga_beli_satuan_aktual","harga_jual","nilai_persediaan","pemasok_referensi","product_id"]
    table(f,cols,430)
    with st.expander("Lihat seluruh atribut teknis katalog"):
        table(f)
    st.download_button("Unduh katalog terfilter (.csv)",f.to_csv(index=False).encode("utf-8-sig"),"katalog_persediaan_terfilter.csv","text/csv")
    section("Layanan digital / non-fisik", "Dikecualikan dari perhitungan KPI dan daftar restock fisik.")
    if non_fisik.empty:
        st.info("Tidak ada layanan non-fisik.")
    else:
        table(non_fisik,["product_id","nama_produk","kategori","satuan","harga_jual","status_stok","catatan_validasi"],250)
    with st.expander("Definisi KPI & transparansi sumber data",expanded=True):
        st.markdown("""
- **Status stok:** habis = 0; menipis = stok positif ≤ minimum; normal = stok > minimum.
- **Rasio stok:** jumlah stok / batas minimum (dibulatkan 2 desimal seperti kode awal).
- **Nilai persediaan:** stok × harga beli satuan aktual/referensi.
- **Estimasi biaya restock:** maksimum(0, minimum − stok) × harga beli; tidak menghitung stok target optimal atau kendala anggaran.
- **Indikasi overstock:** rasio stok ≥ ambang pengguna; belum mempertimbangkan permintaan, lead time, atau kedaluwarsa.
- **Keterbatasan:** bukan data POS lengkap, laporan laba rugi aktual, atau prediksi pasti stockout.
""")
        if source=="Dataset lokal":
            st.caption("Dataset proyek: katalog dan referensi harga beli dari buku kulakan dan 5 faktur distributor UMKM; stok, minimum, harga jual, dan riwayat stok merupakan data sintetis terstruktur untuk pengujian MVP.")
        else:
            st.caption("Sumber master eksternal aktif. Status aktual/sintetis dan kualitas sumber perlu diverifikasi secara terpisah.")


PAGES = {
    "Ringkasan": ("Ringkasan persediaan", "Pantau kondisi stok, nilai persediaan, dan prioritas tindakan."),
    "Prioritas Restock": ("Prioritas restock", "Identifikasi produk yang perlu pengadaan dan pembelian ulang yang perlu ditinjau."),
    "Nilai Persediaan": ("Nilai persediaan", "Pahami konsentrasi modal dan posisi stok per produk."),
    "Pergerakan Stok": ("Pergerakan stok", "Tinjau barang masuk, barang keluar, dan penyesuaian stok pada data sampel."),
    "Katalog & Metodologi": ("Katalog dan metodologi", "Telusuri data produk, definisi indikator, dan keterbatasan analisis."),
}


def main():
    apply_style()
    st.sidebar.markdown('<div class="brand"><div class="brand-name">Inventory Analytics</div><div class="brand-sub">Warung Sembako Mbak Hesti</div></div>',unsafe_allow_html=True)
    st.sidebar.markdown('<div class="nav-label">ANALISIS</div>',unsafe_allow_html=True)
    page=st.sidebar.radio("Navigasi halaman",list(PAGES),key="navigation",label_visibility="collapsed")
    st.sidebar.markdown('<div class="nav-label">PENGATURAN DATA</div>',unsafe_allow_html=True)
    master,mov,source,movement_source=load_sources()
    st.sidebar.divider()
    st.sidebar.markdown("**Capstone ASAH 2026**")
    st.sidebar.caption("Tim A26-CS153 · Inventory Management")
    fisik=master[master["jenis_pengelolaan"].eq("fisik")].copy()
    non_fisik=master[master["jenis_pengelolaan"].eq("non_fisik")].copy()
    # Reset selections only when the available filter options actually change.
    signature=(source,tuple(sorted(fisik["nama_produk"].dropna().astype(str).unique())),tuple(sorted(fisik["kategori"].dropna().astype(str).unique())),tuple(sorted(fisik["pemasok_referensi"].dropna().astype(str).unique())),tuple(sorted(fisik["sumber_data_produk"].dropna().astype(str).unique())),str(fisik["harga_beli_satuan_aktual"].min()),str(fisik["harga_beli_satuan_aktual"].max()))
    if st.session_state.get("filter_signature") != signature:
        clear_filters()
        st.session_state["filter_signature"]=signature
    title,subtitle=PAGES[page]
    st.markdown(f'<div class="page-header"><div class="page-path">Persediaan / {escape(page)}</div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>',unsafe_allow_html=True)
    data_note = "Katalog dan referensi harga aktual; stok, minimum, harga jual, dan riwayat sintetis." if source=="Dataset lokal" else "Master eksternal aktif; status aktual/sintetis belum diverifikasi."
    st.markdown(f'<div class="data-strip"><strong>{escape(source)}</strong> · {escape(data_note)}</div>',unsafe_allow_html=True)
    f,preset,threshold=apply_filters(fisik,show=page!="Pergerakan Stok")
    if page=="Pergerakan Stok":
        movement_view(mov,source,movement_source)
    else:
        st.caption(f"{len(f)} dari {len(fisik)} SKU fisik · {preset} · Pilihan filter kosong = semua")
        f,r,o,normal,habis,menipis=portfolio_summary(f,threshold)
        cat_colors=category_colors(fisik["kategori"])
        if page=="Katalog & Metodologi":
            catalog_view(f,non_fisik,source)
        elif f.empty:
            st.warning("Tidak ada SKU yang sesuai. Ubah filter di atas atau pilih Reset filter.")
        elif page=="Ringkasan":
            overview(f,r,o,normal,habis,menipis,threshold,cat_colors)
        elif page=="Prioritas Restock":
            restock_view(r,o,threshold)
        elif page=="Nilai Persediaan":
            capital_view(f,o,threshold,cat_colors)
    st.divider()
    st.caption("Warung Sembako Mbak Hesti · ASAH 2026 · A26-CS153 | Prototipe pendukung keputusan persediaan")


if __name__ == "__main__":
    main()
