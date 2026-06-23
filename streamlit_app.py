"""
Aplikasi Analisis Kemiripan Wajah (Face Similarity Analyzer) - Streamlit Murni.
Mempertahankan semua formula perhitungan PCA/SVD, visualisasi Matplotlib,
pencarian database, serta pencatatan riwayat SQLite melalui FaceService.
"""
import os
import cv2
import numpy as np
import base64
import time
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ============================================================
# KONFIGURASI HALAMAN — HARUS PALING PERTAMA
# ============================================================
st.set_page_config(
    page_title="AI Face Similarity Analyzer - PCA & SVD",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# IMPORT FACE SERVICE
# ============================================================
from app.services.face_service import FaceService

# ============================================================
# CUSTOM CSS — WARM PASTEL / PREMIUM FUTURISTIC THEME
# ============================================================
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');

    /* ---------- Global ---------- */
    .stApp {
        background-color: #F3E3D0 !important;
        color: #7A4B28 !important;
        font-family: 'Inter', sans-serif;
    }

    /* ---------- Headers ---------- */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif !important;
        color: #AE4066 !important;
        font-weight: 700 !important;
    }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {
        background-color: #FFF5ED !important;
        border-right: 1px solid #EED0B8 !important;
    }

    /* ---------- Tabs ---------- */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #FFF5ED;
        border-radius: 12px;
        padding: 4px;
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #A06B4E;
        font-weight: 600;
        font-family: 'Outfit', sans-serif;
        padding: 8px 18px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #F5D76E, #F39AC7) !important;
        color: #7A4B28 !important;
    }

    /* ---------- Buttons ---------- */
    div.stButton > button {
        background: linear-gradient(135deg, #F5D76E, #F39AC7) !important;
        color: #7A4B28 !important;
        border: none !important;
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        border-radius: 12px !important;
        padding: 0.65rem 1.8rem !important;
        box-shadow: 0 4px 14px rgba(243, 154, 199, 0.45) !important;
        transition: all 0.25s ease !important;
    }
    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(243, 154, 199, 0.7) !important;
    }

    /* ---------- Glass Card ---------- */
    .glass-card {
        background: rgba(255, 248, 241, 0.88);
        border: 1px solid #EED0B8;
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        box-shadow: 0 6px 28px rgba(122, 75, 40, 0.08);
        margin-bottom: 1.2rem;
        transition: border-color 0.25s ease, box-shadow 0.25s ease;
    }
    .glass-card:hover {
        border-color: rgba(255, 102, 179, 0.35);
        box-shadow: 0 8px 36px rgba(122, 75, 40, 0.13);
    }

    /* ---------- Metrics ---------- */
    div[data-testid="metric-container"] {
        background: #FFF5ED;
        border: 1px solid #EED0B8;
        border-radius: 12px;
        padding: 12px 16px;
    }
    div[data-testid="metric-container"] label {
        color: #A06B4E !important;
        font-weight: 600;
    }
    div[data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #AE4066 !important;
        font-family: 'Outfit', sans-serif !important;
        font-weight: 800;
    }

    /* ---------- File uploader ---------- */
    [data-testid="stFileUploaderDropzone"] {
        background: #FFF5ED !important;
        border: 2px dashed #D9908A !important;
        border-radius: 12px !important;
    }

    /* ---------- Misc ---------- */
    .accent-text { color: #AE4066 !important; font-weight: bold; }
    .muted-text  { color: #A06B4E !important; font-size: 0.9rem; }
    hr { border-color: #EED0B8; }
</style>
""",
    unsafe_allow_html=True,
)

# ============================================================
# FACE SERVICE — SINGLETON CACHE
# ============================================================
@st.cache_resource
def get_face_service() -> FaceService:
    return FaceService(
        dataset_path="dataset",
        model_path="pca_model.npz",
        db_path="history.db",
    )

face_service: FaceService | None = None
try:
    face_service = get_face_service()
except Exception as _svc_err:
    st.error(f"Gagal menginisialisasi FaceService: {_svc_err}")

# ============================================================
# SESSION STATE
# ============================================================
for _key in ("last_compare_results", "active_coords_face1", "active_coords_face2"):
    if _key not in st.session_state:
        st.session_state[_key] = None

# ============================================================
# HTML RENDER HELPERS
# ============================================================

def _html_circular_gauge(pct: float, category: str, status: str) -> str:
    """SVG donut gauge dengan skor kemiripan, kategori, dan status MATCH."""
    stroke = f"{pct:.1f}, 100"
    badge_col = "#4CAF50" if status == "MATCH" else "#E74C3C"
    icon = "✅" if status == "MATCH" else "❌"
    return f"""
<div style="display:flex;flex-direction:column;align-items:center;padding:18px;text-align:center;">
  <div style="position:relative;width:180px;height:180px;margin-bottom:14px;">
    <svg viewBox="0 0 36 36" style="width:100%;height:100%;">
      <path d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831"
            fill="none" stroke="#EED0B8" stroke-width="2"/>
      <path d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831"
            fill="none" stroke="#AE4066" stroke-width="2.5"
            stroke-dasharray="{stroke}" stroke-linecap="round"
            style="transition:stroke-dasharray .6s ease;"/>
    </svg>
    <div style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);text-align:center;">
      <div style="font-family:'Outfit',sans-serif;font-size:2.1rem;font-weight:800;color:#7A4B28;">{pct:.1f}%</div>
      <div style="font-size:0.75rem;color:#A06B4E;font-weight:600;text-transform:uppercase;letter-spacing:.5px;">Similarity</div>
    </div>
  </div>
  <div style="display:inline-block;padding:5px 16px;border-radius:50px;background:#FFF5ED;
              border:1.5px solid #AE4066;font-family:'Outfit',sans-serif;font-weight:700;
              font-size:.9rem;color:#AE4066;margin-bottom:10px;">{category}</div>
  <div style="font-family:'Outfit',sans-serif;font-weight:800;font-size:1.25rem;color:{badge_col};">
    {icon} {status}
  </div>
</div>"""


def _html_face_card(b64: str, name: str, gender: str, expr: str, conf: float, detected: bool) -> str:
    """Kartu detail wajah cropped dengan metadata prediksi."""
    det_text  = "YA"    if detected else "TIDAK"
    det_color = "#4CAF50" if detected else "#E74C3C"

    def _row(label, val, val_style=""):
        return (
            f'<div style="display:flex;justify-content:space-between;'
            f'border-bottom:1px solid #EED0B8;padding:4px 0;">'
            f'<span style="font-weight:500;color:#A06B4E;">{label}</span>'
            f'<span style="font-weight:600;{val_style}">{val}</span></div>'
        )

    rows = (
        _row("Terdeteksi", det_text,  f"color:{det_color};")
        + _row("Prediksi",   name,     "color:#AE4066;")
        + _row("Gender",     gender,   "")
        + _row("Ekspresi",   expr,     "")
        + f'<div style="display:flex;justify-content:space-between;padding:4px 0;">'
          f'<span style="font-weight:500;color:#A06B4E;">Confidence</span>'
          f'<span style="font-weight:700;color:#AE4066;">{conf:.1f}%</span></div>'
    )
    return f"""
<div style="display:flex;gap:14px;align-items:center;background:#FFF5ED;
            border:1px solid #EED0B8;border-radius:12px;padding:14px;
            box-shadow:0 4px 14px rgba(122,75,40,0.06);">
  <div style="position:relative;width:108px;height:108px;border-radius:8px;
              overflow:hidden;border:2.5px solid #AE4066;flex-shrink:0;">
    <img src="{b64}" style="width:100%;height:100%;object-fit:cover;"/>
    <div style="position:absolute;bottom:0;left:0;right:0;background:#AE4066CC;
                color:#fff;font-size:.6rem;text-align:center;padding:2px 0;font-weight:700;">
      Eigen 100×100
    </div>
  </div>
  <div style="flex-grow:1;font-family:'Inter',sans-serif;font-size:.84rem;color:#7A4B28;">
    {rows}
  </div>
</div>"""


def _html_feature_bar(label: str, value: float, color: str) -> str:
    """Progress bar horizontal untuk skor kemiripan fitur wajah."""
    return f"""
<div style="margin-bottom:12px;font-family:'Inter',sans-serif;">
  <div style="display:flex;justify-content:space-between;font-weight:600;
              font-size:.84rem;color:#7A4B28;margin-bottom:4px;">
    <span>{label}</span><span>{value:.1f}%</span>
  </div>
  <div style="width:100%;height:8px;background:#EED0B8;border-radius:4px;overflow:hidden;">
    <div style="width:{value}%;height:100%;background:{color};
                border-radius:4px;transition:width .6s ease;"></div>
  </div>
</div>"""


def _html_history_table(rows: list) -> str:
    """Tabel HTML riwayat perbandingan dengan thumbnail wajah."""
    if not rows:
        return (
            '<div style="text-align:center;padding:40px;color:#A06B4E;">'
            '<p style="font-size:1.05rem;font-weight:500;">'
            "Belum ada riwayat perbandingan. Jalankan analisis di tab Analisis Wajah!</p></div>"
        )

    head = """
<div style="overflow-x:auto;">
<table style="width:100%;border-collapse:collapse;font-family:'Inter',sans-serif;font-size:.84rem;">
  <thead>
    <tr style="border-bottom:2px solid #D9908A;color:#AE4066;font-weight:700;">
      <th style="padding:10px;">Wajah 1</th>
      <th style="padding:10px;">Wajah 2</th>
      <th style="padding:10px;">Tanggal</th>
      <th style="padding:10px;">Skor</th>
      <th style="padding:10px;">Kategori</th>
      <th style="padding:10px;">Metode</th>
      <th style="padding:10px;">Status</th>
    </tr>
  </thead><tbody>"""

    body = ""
    for r in rows:
        bc   = "#4CAF50" if r["status"] == "MATCH" else "#E74C3C"
        icon = "✅"       if r["status"] == "MATCH" else "❌"
        body += f"""
  <tr style="border-bottom:1px solid #EED0B8;vertical-align:middle;">
    <td style="padding:8px 10px;">
      <img src="{r['face1_b64']}" style="width:40px;height:40px;border-radius:5px;
           border:1.5px solid #AE4066;object-fit:cover;"/>
    </td>
    <td style="padding:8px 10px;">
      <img src="{r['face2_b64']}" style="width:40px;height:40px;border-radius:5px;
           border:1.5px solid #AE4066;object-fit:cover;"/>
    </td>
    <td style="padding:8px 10px;color:#7A4B28;font-weight:500;">{r['timestamp']}</td>
    <td style="padding:8px 10px;color:#AE4066;font-weight:700;">{r['similarity']:.1f}%</td>
    <td style="padding:8px 10px;color:#7A4B28;">{r['category']}</td>
    <td style="padding:8px 10px;color:#7A4B28;text-transform:capitalize;">{r['method']}</td>
    <td style="padding:8px 10px;">
      <span style="padding:2px 7px;border-radius:4px;font-weight:700;font-size:.75rem;
                   background:{bc}20;color:{bc};border:1px solid {bc}40;">
        {icon} {r['status']}
      </span>
    </td>
  </tr>"""

    return head + body + "</tbody></table></div>"


# ============================================================
# MATPLOTLIB CHART HELPERS  (semua warna pakai hex / tuple 0-1)
# ============================================================

# Warna tema — format Matplotlib-safe (hex)
_CLR_BG_AXES  = "#FFF5ED"
_CLR_BG_FIG   = "#F3E3D0"
_CLR_PRIMARY  = "#AE4066"
_CLR_SECONDARY= "#9AA8FF"
_CLR_TEXT     = "#7A4B28"
_CLR_MUTED    = "#A06B4E"
_CLR_GRID     = "#C8A882"   # warna grid ≈ rgba(122,75,40,0.15) dalam hex


def _mpl_style(fig, *axes):
    """Terapkan tema warm-pastel ke figure & axes secara konsisten."""
    fig.patch.set_facecolor(_CLR_BG_FIG)
    for ax in axes:
        ax.set_facecolor(_CLR_BG_AXES)
        ax.tick_params(colors=_CLR_TEXT, labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(_CLR_GRID)
        ax.grid(True, linestyle="--", alpha=0.4, color=_CLR_GRID)


def plot_explained_variance(model, limit: int = 30) -> plt.Figure:
    """Bar + Line chart Explained Variance Ratio — 100% Matplotlib-safe."""
    var_data   = face_service.visualizer.get_explained_variance_data(model, limit)
    individual = var_data["individual"]
    cumulative = var_data["cumulative"]
    x_labels   = [f"PC{i+1}" for i in range(len(individual))]
    x_idx      = list(range(len(individual)))

    fig, ax1 = plt.subplots(figsize=(9, 4))
    _mpl_style(fig, ax1)

    ax1.bar(x_idx, individual, color=_CLR_SECONDARY, alpha=0.75,
            edgecolor=_CLR_TEXT, linewidth=0.6, label="Individual Variance (%)")
    ax1.set_ylabel("Individual Variance (%)", color=_CLR_TEXT, fontsize=9, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=_CLR_TEXT)
    ax1.set_xlabel("Principal Components", color=_CLR_TEXT, fontsize=9, fontweight="bold")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(x_labels, rotation=75, fontsize=7)

    ax2 = ax1.twinx()
    ax2.set_facecolor(_CLR_BG_AXES)
    ax2.plot(x_idx, cumulative, color=_CLR_PRIMARY, linewidth=2,
             marker="o", markersize=4, label="Cumulative Variance (%)")
    ax2.set_ylabel("Cumulative Variance (%)", color=_CLR_PRIMARY, fontsize=9, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=_CLR_PRIMARY)

    ax1.set_title("Explained Variance Ratio (PCA via SVD)",
                  fontsize=11, color=_CLR_PRIMARY, fontweight="bold", pad=10)

    # Legend — gunakan tuple warna bukan string CSS
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right",
               facecolor=_CLR_BG_AXES,
               edgecolor=_CLR_GRID,       # hex — tidak ada CSS rgba()
               fontsize=8)

    plt.tight_layout()
    return fig


def plot_pca_projection(model, face1_coords=None, face2_coords=None) -> plt.Figure:
    """Scatter plot PC1 vs PC2 seluruh database + wajah input aktif."""
    fig, ax = plt.subplots(figsize=(9, 5))
    _mpl_style(fig, ax)

    w = model.face_weights
    ax.scatter(w[:, 0], w[:, 1], color=_CLR_MUTED, alpha=0.3, s=18,
               label="Database Wajah", zorder=2)

    if face1_coords:
        ax.scatter(face1_coords["x"], face1_coords["y"],
                   color="#FF66B3", edgecolors=_CLR_TEXT, linewidths=0.8,
                   s=160, marker="D", label="Wajah 1 (Input)", zorder=5)
    if face2_coords:
        ax.scatter(face2_coords["x"], face2_coords["y"],
                   color="#00C8E0", edgecolors=_CLR_TEXT, linewidths=0.8,
                   s=160, marker="^", label="Wajah 2 (Input)", zorder=5)

    ax.set_title("PCA Projection Space — PC1 vs PC2",
                 fontsize=11, color=_CLR_PRIMARY, fontweight="bold", pad=10)
    ax.set_xlabel("Principal Component 1 (PC1)", color=_CLR_TEXT, fontsize=9, fontweight="bold")
    ax.set_ylabel("Principal Component 2 (PC2)", color=_CLR_TEXT, fontsize=9, fontweight="bold")
    ax.legend(facecolor=_CLR_BG_AXES, edgecolor=_CLR_GRID, fontsize=8)

    plt.tight_layout()
    return fig


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    logo_path = "assets/img/facematch-logo.png"
    if os.path.exists(logo_path):
        _, col_logo, _ = st.columns([1, 2, 1])
        with col_logo:
            st.image(logo_path, width=100)
    st.markdown(
        '<div style="text-align:center;">'
        '<h2 style="margin-bottom:3px; margin-top:2px;">Face Similarity</h2>'
        '<p class="muted-text">PCA &amp; SVD Manual Engine</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("### Status Layanan")
    if face_service and face_service.model:
        st.success("✅ Model PCA Aktif")
        st.write(f"Total Citra: **{len(face_service.model.labels)}**")
        st.write(f"Komponen Utama: **{len(face_service.model.eigenfaces)}**")
    else:
        st.warning("⚠️ Model belum dimuat / dilatih")
    st.markdown("---")
    st.info(
        "Menggunakan **PCA** dan **SVD manual** untuk ekstraksi Eigenfaces "
        "dan pengukuran kemiripan wajah secara matematis."
    )

    left, right = st.columns([1.2,1])

    with left:
        st.markdown("""
        <div class="hero-badge">
            Streamlit & Manual SVD Engine
        </div>

        <h1 class="hero-title">
            Face Similarity Analyzer
        </h1>

        <p class="hero-desc">
            Bandingkan dua wajah menggunakan PCA dan SVD
            untuk menemukan tingkat kemiripan secara akurat
            melalui ekstraksi eigenfaces dan ruang fitur.
        </p>
        """, unsafe_allow_html=True)

        col1,col2 = st.columns(2)

        with col1:
            st.button("▶ Mulai Analisis")

        with col2:
            st.button("ℹ Pelajari Teknologi")

with right:
    st.image(
        "assets/img/facematch-logo.png",
        use_container_width=True
    )
# ============================================================
# HEADER
# ============================================================
st.markdown(
    '<h1 style="font-family:Outfit,sans-serif;font-size:2.2rem;margin-bottom:4px;">'
    '👤 Face <span style="color:#AE4066;">Similarity Analyzer</span></h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p style="color:#A06B4E;margin-top:0;margin-bottom:1rem;">'
    "Analisis kemiripan wajah berbasis <strong>PCA &amp; SVD</strong> · "
    "Haar Cascade Detection · Cosine / Euclidean / Mahalanobis</p>",
    unsafe_allow_html=True,
)

# ============================================================
# TABS
# ============================================================
tab_home, tab_compare, tab_search, tab_visualize, tab_history = st.tabs([
    "🏠 Beranda",
    "🔍 Analisis Wajah",
    "👤 Cari Wajah Database",
    "📈 Visualisasi PCA",
    "📜 Riwayat & Pengaturan",
])

# ─────────────────────────────────────────────
# TAB 1: BERANDA
# ─────────────────────────────────────────────
with tab_home:
    col_l, col_r = st.columns([1.3, 0.7])
    with col_l:
        st.markdown(
            '<span style="background:#FFAD8B;color:#fff;padding:4px 14px;border-radius:50px;'
            'font-size:.82rem;font-weight:700;">STREAMLIT · SVD MANUAL ENGINE</span>',
            unsafe_allow_html=True,
        )
        st.markdown("## Analisis Kemiripan Wajah Berbasis Matematika Komputasi")
        st.write(
            "Bandingkan dua citra wajah, ukur persentase kemiripan fitur regional, "
            "dan petakan wajah ke ruang fitur berdimensi rendah (Eigenspace). "
            "Seluruh komputasi dilakukan secara **manual** menggunakan "
            "**Singular Value Decomposition (SVD)**."
        )
        st.markdown("### Fitur Utama")
        features_list = [
            "🎯 **Deteksi & Alignment Wajah** — Haar Cascade + eye-based rotation correction",
            "📊 **Fitur Regional** — kemiripan mata, hidung, bibir, rahang, kulit (HSV histogram)",
            "🔥 **Heatmap Pixel** — visualisasi spasial selisih intensitas antar piksel",
            "📈 **PCA Projection** — scatter plot PC1 vs PC2 dengan posisi wajah input",
            "🔍 **Pencarian Database** — Top-5 identitas terdekat",
            "📜 **Riwayat SQLite** — setiap perbandingan dicatat otomatis ke local DB",
        ]
        for f in features_list:
            st.markdown(f"- {f}")

    with col_r:
        # Animasi canvas particle mesh — menggunakan st.html (Streamlit ≥1.37)
        mesh_html = """<!DOCTYPE html>
<html><head><style>
  body { margin:0; background:#131a2e; border-radius:16px; overflow:hidden; }
  canvas { display:block; }
</style></head>
<body>
<canvas id="c"></canvas>
<script>
  const c   = document.getElementById('c');
  const ctx = c.getContext('2d');
  c.width   = c.offsetWidth  || 350;
  c.height  = c.offsetHeight || 280;
  const W = c.width, H = c.height;

  const pts = Array.from({length:38}, () => ({
    x: Math.random()*W, y: Math.random()*H,
    vx: (Math.random()-.5)*.5, vy: (Math.random()-.5)*.5,
    r: Math.random()*2+1
  }));

  function draw(){
    ctx.clearRect(0,0,W,H);
    // grid
    ctx.strokeStyle='rgba(255,102,179,.04)'; ctx.lineWidth=.5;
    for(let x=0;x<W;x+=28){ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,H);ctx.stroke();}
    for(let y=0;y<H;y+=28){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(W,y);ctx.stroke();}
    // links
    for(let i=0;i<pts.length;i++){
      const p=pts[i]; p.x+=p.vx; p.y+=p.vy;
      if(p.x<0||p.x>W) p.vx*=-1;
      if(p.y<0||p.y>H) p.vy*=-1;
      for(let j=i+1;j<pts.length;j++){
        const q=pts[j], d=Math.hypot(p.x-q.x,p.y-q.y);
        if(d<75){
          ctx.strokeStyle=`rgba(154,168,255,${(1-d/75)*.3})`;
          ctx.lineWidth=.7;
          ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(q.x,q.y);ctx.stroke();
        }
      }
      ctx.beginPath();ctx.arc(p.x,p.y,p.r,0,Math.PI*2);
      ctx.fillStyle='#FF66B3';ctx.fill();
    }
    requestAnimationFrame(draw);
  }
  draw();
</script>
</body></html>"""
        st.html(f'<div style="border-radius:16px;overflow:hidden;border:1.5px solid #AE406640;height:310px;">{mesh_html}</div>')


# ─────────────────────────────────────────────
# TAB 2: ANALISIS WAJAH
# ─────────────────────────────────────────────
with tab_compare:
    if face_service is None or face_service.model is None:
        st.warning("Silakan latih / muat model PCA di tab **Riwayat & Pengaturan** terlebih dahulu.")
    else:
        # --- Upload ---
        st.markdown('<div class="glass-card"><h3>📁 Unggah Foto Wajah</h3></div>', unsafe_allow_html=True)
        col_u1, col_u2 = st.columns(2)
        with col_u1:
            file1 = st.file_uploader("Wajah Pertama", type=["jpg","jpeg","png"], key="up_f1")
            if file1:
                st.image(file1, width=210, caption="Preview — Wajah 1")
        with col_u2:
            file2 = st.file_uploader("Wajah Kedua",   type=["jpg","jpeg","png"], key="up_f2")
            if file2:
                st.image(file2, width=210, caption="Preview — Wajah 2")

        # --- Parameter ---
        st.markdown('<div class="glass-card"><h4>⚙️ Pengaturan Parameter</h4></div>', unsafe_allow_html=True)
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            threshold = st.slider("Threshold Kemiripan (%)", 40, 100, 70, 5)
            threshold_mode = st.radio(
                "Mode Threshold",
                ["gte", "gt"],
                format_func=lambda v: "≥  Sama Dengan atau Di Atas" if v=="gte" else ">  Harus Lebih Besar Dari",
            )
        with col_p2:
            num_components = st.selectbox("Jumlah PC (Principal Components)", [20,30,50,100,150,200], index=3)
            similarity_method = st.selectbox(
                "Metode Kemiripan",
                ["cosine","euclidean","mahalanobis"],
                format_func=lambda v: {
                    "cosine"       : "Cosine Similarity (Arah Bobot Eigen)",
                    "euclidean"    : "Euclidean Distance (Jarak Geometris)",
                    "mahalanobis"  : "Mahalanobis Distance (Variansi Spasial)",
                }[v],
            )

        # --- Tombol & Komputasi ---
        btn_cmp = st.button("🚀 Bandingkan Sekarang", key="btn_compare")

        if btn_cmp:
            if not file1 or not file2:
                st.error("Silakan pilih kedua foto wajah terlebih dahulu!")
            else:
                with st.status("Memproses Analisis Wajah…", expanded=True) as _s:
                    st.write("🔍 Deteksi wajah (Haar Cascade)…");        time.sleep(0.4)
                    st.write("📏 Alignment (eye-based rotation)…");        time.sleep(0.4)
                    st.write("⚙️  Proyeksi ke ruang fitur PCA (SVD)…");   time.sleep(0.4)
                    st.write("🧮 Menghitung skor kemiripan…");              time.sleep(0.3)
                    try:
                        b1 = file1.getvalue()
                        b2 = file2.getvalue()
                        res = face_service.compare(
                            img1_bytes=b1, img2_bytes=b2,
                            threshold=float(threshold),
                            threshold_mode=threshold_mode,
                            num_components=int(num_components),
                            similarity_method=similarity_method,
                        )
                        st.session_state.last_compare_results = res

                        # Koordinat PC1/PC2 untuk scatter — pakai data dari face_weights result
                        # (ambil dari history terbaru agar tidak decode ulang)
                        try:
                            hist = face_service.history_repo.get_all_history(limit=1)
                            if hist:
                                f1b64 = hist[0]["face1_b64"].split(",")[-1]
                                f2b64 = hist[0]["face2_b64"].split(",")[-1]
                                arr1 = np.frombuffer(base64.b64decode(f1b64), np.uint8)
                                arr2 = np.frombuffer(base64.b64decode(f2b64), np.uint8)
                                g1 = cv2.imdecode(arr1, cv2.IMREAD_GRAYSCALE)
                                g2 = cv2.imdecode(arr2, cv2.IMREAD_GRAYSCALE)
                                if g1 is not None and g2 is not None:
                                    w1 = face_service.model.project(g1.flatten().astype(np.float64))
                                    w2 = face_service.model.project(g2.flatten().astype(np.float64))
                                    st.session_state.active_coords_face1 = {"x": float(w1[0]), "y": float(w1[1])}
                                    st.session_state.active_coords_face2 = {"x": float(w2[0]), "y": float(w2[1])}
                        except Exception:
                            pass  # koordinat opsional

                        _s.update(label="✅ Analisis Selesai!", state="complete")
                    except Exception as _err:
                        _s.update(label="❌ Gagal!", state="error")
                        st.error(f"Error: {_err}")

        # --- Tampilkan Hasil ---
        if st.session_state.last_compare_results is not None:
            res = st.session_state.last_compare_results

            st.markdown("---")
            st.markdown('<div class="glass-card"><h3>📊 Laporan Analisis Wajah</h3></div>', unsafe_allow_html=True)

            # Baris 1: Gauge | Face 1 | Face 2
            cg, cf1, cf2 = st.columns([1, 1.15, 1.15])
            with cg:
                st.markdown(_html_circular_gauge(res.similarity_score, res.category, res.match_status), unsafe_allow_html=True)
            with cf1:
                st.markdown("#### 👤 Wajah Pertama")
                st.markdown(_html_face_card(
                    res.face1_b64, res.face1_detail.name, res.face1_detail.gender,
                    res.face1_detail.expression, res.face1_detail.confidence,
                    res.face1_detail.face_detected,
                ), unsafe_allow_html=True)
            with cf2:
                st.markdown("#### 👤 Wajah Kedua")
                st.markdown(_html_face_card(
                    res.face2_b64, res.face2_detail.name, res.face2_detail.gender,
                    res.face2_detail.expression, res.face2_detail.confidence,
                    res.face2_detail.face_detected,
                ), unsafe_allow_html=True)

            # Baris 2: Feature bars | Heatmap
            cb, ch = st.columns([1.3, 0.7])
            with cb:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown("<h4>📋 Kemiripan Fitur Spasial</h4>", unsafe_allow_html=True)
                COLORS = ["#FF66B3","#9AA8FF","#AE4066","#FF66B3","#9AA8FF","#AE4066"]
                LABELS = ["Mata","Hidung","Bibir","Rahang","Bentuk Wajah","Warna Kulit (HSV)"]
                KEYS   = ["eyes","nose","lips","jaw","shape","skin"]
                for lbl, key, col in zip(LABELS, KEYS, COLORS):
                    val = getattr(res.features, key, 0.0)
                    st.markdown(_html_feature_bar(f"Kemiripan {lbl}", val, col), unsafe_allow_html=True)
                # Overall (gradient simulasi dengan satu warna saja agar HTML aman)
                st.markdown(_html_feature_bar(
                    "Kemiripan Keseluruhan (Weighted)", res.features.overall, "#F39AC7"
                ), unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

            with ch:
                st.markdown('<div class="glass-card" style="text-align:center;">', unsafe_allow_html=True)
                st.markdown("<h4>🔥 Heatmap Piksel</h4>", unsafe_allow_html=True)
                st.caption("Biru=berbeda · Hijau=mirip · Merah=sangat mirip")
                hmap_bytes = base64.b64decode(res.heatmap_b64.split(",")[1])
                st.image(hmap_bytes, width=185, caption="Spatial Similarity Heatmap")
                st.markdown('</div>', unsafe_allow_html=True)

            # Baris 3: Insights | Stats
            ci, cs = st.columns([1.3, 0.7])
            with ci:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown("<h4>✨ AI Insights</h4>", unsafe_allow_html=True)
                for ins in res.insights:
                    st.markdown(f"- {ins}")
                st.markdown('</div>', unsafe_allow_html=True)
            with cs:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown("<h4>📊 Statistik Tambahan</h4>", unsafe_allow_html=True)
                m1, m2 = st.columns(2)
                m1.metric("Similarity",  f"{res.stats['similarity_score']:.1f}%")
                m2.metric("Face Dist.",  f"{res.stats['face_distance']:.3f}")
                m3, m4 = st.columns(2)
                m3.metric("Exp. Var.",   f"{res.stats['explained_variance']}%")
                m4.metric("PCA Comps",   str(res.stats['pca_components']))
                m5, m6 = st.columns(2)
                m5.metric("Confidence",  f"{res.stats['confidence']:.1f}%")
                m6.metric("Waktu",       f"{res.stats['processing_time']}s")
                st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
# TAB 3: CARI WAJAH DATABASE
# ─────────────────────────────────────────────
with tab_search:
    if face_service is None or face_service.model is None:
        st.warning("Silakan latih / muat model PCA terlebih dahulu.")
    else:
        st.markdown(
            '<div class="glass-card"><h3>🔍 Cari Wajah Terdekat di Database</h3>'
            '<p>Unggah satu foto wajah untuk menemukan identitas paling mirip '
            'dari 107 figur dalam database PCA.</p></div>',
            unsafe_allow_html=True,
        )
        search_file  = st.file_uploader("Pilih Foto Wajah", type=["jpg","jpeg","png"], key="srch_file")
        srch_comps   = st.selectbox("Jumlah PC yang Digunakan", [20,30,50,100,150,200], index=3, key="srch_comp")
        btn_srch     = st.button("🔍 Mulai Pencocokan", key="btn_search")

        if btn_srch:
            if not search_file:
                st.error("Silakan unggah foto wajah terlebih dahulu!")
            else:
                with st.spinner("Mencari kecocokan terdekat…"):
                    try:
                        srch_bytes = search_file.getvalue()
                        srch_res   = face_service.search_database(srch_bytes, int(srch_comps))

                        sc1, sc2 = st.columns([0.75, 1.25])
                        with sc1:
                            st.markdown('<div class="glass-card" style="text-align:center;">', unsafe_allow_html=True)
                            st.markdown("##### Wajah Masukan (Normalized)")
                            q_bytes = base64.b64decode(srch_res["query_face_b64"].split(",")[1])
                            st.image(q_bytes, width=140)
                            st.markdown('</div>', unsafe_allow_html=True)
                        with sc2:
                            st.markdown("##### Hasil Pencarian — Top 5 Identitas")
                            for i, m in enumerate(srch_res["matches"]):
                                badge = "🟢 MATCH" if m["match_status"]=="MATCH" else "🔴 NOT MATCH"
                                st.markdown(f"""
<div style="background:#FFF5ED;border-radius:10px;padding:10px 14px;
            margin-bottom:8px;border-left:4px solid #AE4066;
            display:flex;justify-content:space-between;align-items:center;">
  <div>
    <span style="font-weight:700;color:#AE4066;font-size:.97rem;">{i+1}. {m['name']}</span><br/>
    <span style="color:#A06B4E;font-size:.8rem;">Gender: {m['gender']} · Conf: {m['confidence']:.1f}%</span>
  </div>
  <div style="text-align:right;">
    <span style="font-weight:700;color:#7A4B28;font-size:1.05rem;margin-right:12px;">{m['similarity']:.1f}% Cocok</span>
    <span style="font-size:.82rem;font-weight:700;padding:3px 8px;border-radius:4px;
                 background:rgba(122,75,40,.06);">{badge}</span>
  </div>
</div>""", unsafe_allow_html=True)
                    except Exception as _e:
                        st.error(f"Gagal mencari kecocokan: {_e}")


# ─────────────────────────────────────────────
# TAB 4: VISUALISASI PCA
# ─────────────────────────────────────────────
with tab_visualize:
    if face_service is None or face_service.model is None:
        st.warning("Model PCA belum dimuat.")
    else:
        st.markdown('<div class="glass-card"><h3>📈 Visualisasi & Analisis Matematis PCA</h3></div>', unsafe_allow_html=True)

        # Chart: Variance + Projection
        col_chart1, col_chart2 = st.columns(2)
        with col_chart1:
            st.markdown("#### Explained Variance Ratio")
            st.caption("Informasi wajah yang dipertahankan seiring penambahan PC.")
            st.pyplot(plot_explained_variance(face_service.model, limit=30), use_container_width=True)

        with col_chart2:
            st.markdown("#### PCA 2D Projection Space")
            st.caption("Sebaran database · wajah input ditandai jika sudah dianalisis.")
            st.pyplot(
                plot_pca_projection(
                    face_service.model,
                    st.session_state.active_coords_face1,
                    st.session_state.active_coords_face2,
                ),
                use_container_width=True,
            )

        st.markdown("---")
        with st.expander("🧮 Penjelasan Matematika PCA & SVD", expanded=False):
            st.markdown("##### 1. Centering Data Citra")
            st.write(
                "Setiap citra $100 \\times 100$ piksel diubah ke vektor $\\mathbf{x} \\in \\mathbb{R}^{10000}$, "
                "lalu dikurangi wajah rata-rata $\\Psi$ (mean face):"
            )
            st.latex(r"\mathbf{x}_{centered} = \mathbf{x} - \Psi")

            st.markdown("##### 2. Singular Value Decomposition (SVD)")
            st.write(
                "PCA dilakukan melalui SVD langsung pada matriks data terpusat "
                "$X_{c} \\in \\mathbb{R}^{N \\times 10000}$ untuk menghindari "
                "komputasi matriks kovarians $10000 \\times 10000$:"
            )
            st.latex(r"X_c = U \Sigma V^T")
            st.write(
                "Kolom-kolom $V$ adalah **Eigenfaces** — basis ortogonal yang "
                "mewakili arah variasi maksimum dalam data wajah."
            )

            st.markdown("##### 3. Proyeksi & Pengukuran Kemiripan")
            st.write(
                "Wajah baru $\\mathbf{x}$ diproyeksikan ke $K$ komponen utama:"
            )
            st.latex(r"\mathbf{w} = V_K^T (\mathbf{x} - \Psi)")
            st.write(
                "Skor kemiripan dihitung menggunakan **Cosine Similarity** "
                "(arah vektor bobot $\\mathbf{w}$), **Euclidean Distance** "
                "(jarak geometris), atau **Mahalanobis Distance** "
                "(terbobot oleh variansi per komponen)."
            )

            st.markdown("##### 4. Formula Cosine Similarity")
            st.latex(r"\text{Sim}(\mathbf{w}_1, \mathbf{w}_2) = \frac{\mathbf{w}_1 \cdot \mathbf{w}_2}{\|\mathbf{w}_1\| \cdot \|\mathbf{w}_2\|}")
            st.write(
                "Hasil dipetakan ke skala $[0, 100]\\%$: "
                "$\\text{Score} = \\frac{\\text{Sim}+1}{2} \\times 100$"
            )


# ─────────────────────────────────────────────
# TAB 5: RIWAYAT & PENGATURAN
# ─────────────────────────────────────────────
with tab_history:
    st.markdown('<div class="glass-card"><h3>📜 Log Riwayat Perbandingan Wajah</h3></div>', unsafe_allow_html=True)

    if face_service is None:
        st.warning("FaceService tidak tersedia.")
    else:
        # Kontrol jumlah record + tombol hapus
        hcol1, hcol2 = st.columns([2, 1])
        with hcol1:
            limit_logs = st.slider("Tampilkan Riwayat Terbaru (record)", 5, 50, 15, 5)
        with hcol2:
            st.markdown("<br/>", unsafe_allow_html=True)
            if st.button("🗑️ Hapus Semua Riwayat"):
                face_service.history_repo.clear_all()
                st.success("Semua riwayat berhasil dihapus!")
                time.sleep(0.4)
                st.rerun()

        try:
            hist_data = face_service.history_repo.get_all_history(limit=limit_logs)
            st.markdown(_html_history_table(hist_data), unsafe_allow_html=True)
        except Exception as _he:
            st.error(f"Gagal memuat riwayat: {_he}")

        # Pelatihan Ulang Model
        st.markdown("---")
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### ⚙️ Pelatihan Ulang Model PCA")
        st.write(
            "Letakkan subfolder identitas yang berisi foto wajah di dalam folder `dataset/` "
            "(misal: `dataset/nama_orang/foto.jpg`), lalu klik tombol berikut."
        )
        max_pc = st.number_input("Jumlah Maksimum PC (Principal Components)", 20, 400, 200, 10)
        if st.button("🔄 Mulai Pelatihan PCA"):
            with st.spinner("Melatih model PCA via SVD manual…"):
                try:
                    tr = face_service.train_pca_model(max_components=int(max_pc))
                    st.success("✅ Pelatihan berhasil!")
                    st.write(f"- Citra terlatih  : **{tr['num_images']}**")
                    st.write(f"- Identitas       : **{tr['num_identities']}**")
                    st.write(f"- Komponen terbentuk: **{tr['num_components']}**")
                    time.sleep(1)
                    st.cache_resource.clear()
                    st.rerun()
                except Exception as _te:
                    st.error(f"Pelatihan gagal: {_te}")
                    st.info("Pastikan folder `dataset/<nama_identitas>/` berisi file gambar yang valid.")
        st.markdown('</div>', unsafe_allow_html=True)
