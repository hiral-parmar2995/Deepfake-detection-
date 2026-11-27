"""
app.py - Deepfake Shield Forensics Dashboard  (v2 · redesigned UI + interactive graphics)
-----------------------------------------------------------------------------------------
Streamlit dashboard for image / video deepfake screening with three CNN models,
Grad-CAM explanations, multi-model consensus, and evaluation reports.

New in this version
  * Interactive Plotly gauge, zoomable image inspector, Grad-CAM intensity slider
  * Facial-region attention heatmap derived from the Grad-CAM map
  * Model-consensus bar + radar charts with the decision threshold drawn in
  * Video timeline with hover, flagged-frame colouring, frame scrubber and score histogram
  * Interactive benchmark chart on the Reports tab, redesigned pipeline view

Run:  pip install plotly   (once)
      streamlit run app.py
"""

import hashlib
import os
import re
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn.functional as F

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from face_detector import FaceDetector          # noqa: E402
from gradcam_utils import generate_gradcam      # noqa: E402
from model import load_checkpoint               # noqa: E402
from video_utils import frame_transform, predict_video  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_ST_VER = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])
FULL = {"width": "stretch"} if _ST_VER >= (1, 50) else {"use_container_width": True}

GREEN, RED, AMBER, CYAN, SLATE, INDIGO = "#10b981", "#f43f5e", "#f59e0b", "#38bdf8", "#64748b", "#818cf8"
MIN_TEST_IMAGES_PER_CLASS = 25

MODEL_CONFIGS = {
    "ResNet-50": {
        "key": "resnet50", "file": "deepfake_resnet50.pt",
        "fallback": ("deepfake_resnet18.pt", "resnet18"),
        "tag": "DEEP RESIDUAL", "accent": CYAN, "icon": "◈",
        "desc": "50-layer residual network with bottleneck blocks. ImageNet-pretrained, fine-tuned.",
    },
    "EfficientNet-B0": {
        "key": "efficientnet", "file": "deepfake_efficientnet.pt", "fallback": None,
        "tag": "FAST & COMPACT", "accent": GREEN, "icon": "◉",
        "desc": "Compound-scaled MBConv architecture. High accuracy-to-latency ratio ideal for real-time video screening.",
    },
    "Xception Net": {
        "key": "xception", "file": "deepfake_xception.pt", "fallback": None,
        "tag": "COMPACT, FROM SCRATCH", "accent": INDIGO, "icon": "◇",
        "desc": "Small custom depthwise-separable CNN trained from scratch (not the pretrained Xception used in the literature).",
    },
}

# Approximate horizontal bands of the aligned 224x224 face crop (used for the attention heatmap)
FACE_ZONES = [
    ("Forehead & hairline", 0.00, 0.28),
    ("Eyes & brows", 0.28, 0.50),
    ("Nose & cheeks", 0.50, 0.72),
    ("Mouth & jaw", 0.72, 1.00),
]

# --------------------------------------------------------------------------- styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600;700&display=swap');

:root {
  --green:%GREEN%; --red:%RED%; --amber:%AMBER%; --cyan:%CYAN%; --indigo:%INDIGO%;
  --bg:#070b14; --panel:rgba(15,23,42,.72); --line:rgba(148,163,184,.14);
  --txt:#e2e8f0; --muted:#94a3b8;
}

html, body, [class*="css"] { font-family:'Inter',-apple-system,BlinkMacSystemFont,sans-serif; }
.stApp {
  background:
    radial-gradient(1100px 500px at 8% -5%, rgba(56,189,248,.10), transparent 60%),
    radial-gradient(900px 520px at 95% 0%, rgba(129,140,248,.12), transparent 60%),
    radial-gradient(800px 600px at 50% 120%, rgba(244,63,94,.06), transparent 60%),
    var(--bg);
  color:var(--txt);
}
.stApp::before {               /* faint tech grid */
  content:""; position:fixed; inset:0; pointer-events:none; z-index:0;
  background-image:linear-gradient(rgba(148,163,184,.035) 1px, transparent 1px),
                   linear-gradient(90deg, rgba(148,163,184,.035) 1px, transparent 1px);
  background-size:44px 44px;
  mask-image:radial-gradient(ellipse at 50% 0%, #000 0%, transparent 75%);
  -webkit-mask-image:radial-gradient(ellipse at 50% 0%, #000 0%, transparent 75%);
}
.block-container { padding-top:2rem; padding-bottom:3rem; max-width:1320px; position:relative; z-index:1; }
header[data-testid="stHeader"] { background:transparent; }

@keyframes fadeUp { from { opacity:0; transform:translateY(10px);} to { opacity:1; transform:none;} }
@keyframes pulseDot { 0%,100% { box-shadow:0 0 0 0 rgba(16,185,129,.55);} 50% { box-shadow:0 0 0 6px rgba(16,185,129,0);} }
@keyframes scan { 0% { transform:translateX(-120%);} 100% { transform:translateX(420%);} }
@keyframes ring { 0% { box-shadow:0 0 0 0 var(--c);} 70%,100% { box-shadow:0 0 0 14px transparent;} }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] { background:linear-gradient(180deg,#0c1220 0%,#0a0f1c 100%); border-right:1px solid var(--line); }
.brand { display:flex; align-items:center; gap:.75rem; margin:.2rem 0 .2rem; }
.brand-name { font-size:1.2rem; font-weight:800; letter-spacing:-.02em; color:#f8fafc; line-height:1.1; }
.brand-sub { font-family:'JetBrains Mono',monospace; font-size:.66rem; letter-spacing:.12em; color:var(--cyan); }
.side-h { font-family:'JetBrains Mono',monospace; font-size:.7rem; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); margin:.9rem 0 .4rem; }

/* ---------- Hero ---------- */
.hero {
  position:relative; overflow:hidden; padding:1.7rem 2rem; border-radius:22px; margin-bottom:1.4rem;
  background:linear-gradient(135deg, rgba(15,23,42,.96) 0%, rgba(24,34,56,.88) 100%);
  border:1px solid rgba(56,189,248,.22);
  box-shadow:0 24px 50px -18px rgba(0,0,0,.7), inset 0 1px 0 rgba(255,255,255,.07);
  animation:fadeUp .5s ease both;
}
.hero::before { content:""; position:absolute; top:0; left:0; right:0; height:3px; background:linear-gradient(90deg,#38bdf8,#818cf8,#f43f5e); }
.hero::after  { content:""; position:absolute; top:0; bottom:0; width:22%; left:0;
  background:linear-gradient(90deg, transparent, rgba(56,189,248,.10), transparent); animation:scan 6s linear infinite; pointer-events:none; }
.hero-top { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1.2rem; position:relative; z-index:1; }
.hero-l { display:flex; align-items:center; gap:1.1rem; }
.hero h1 { margin:0; padding:0; font-size:2.1rem; font-weight:800; letter-spacing:-.035em; line-height:1.1;
  background:linear-gradient(90deg,#fff 30%,#93c5fd 100%); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.hero p { margin:.35rem 0 0; color:var(--muted); font-size:.95rem; }
.live { display:inline-flex; align-items:center; gap:.45rem; font-family:'JetBrains Mono',monospace; font-size:.68rem; letter-spacing:.14em; color:var(--green); margin-bottom:.35rem; }
.live i { width:8px; height:8px; border-radius:50%; background:var(--green); animation:pulseDot 2s infinite; display:inline-block; }
.telemetry-bar { display:flex; gap:.6rem; flex-wrap:wrap; }
.telem { min-width:118px; padding:.55rem .85rem; border-radius:12px; background:rgba(8,13,26,.75); border:1px solid rgba(148,163,184,.18); }
.telem span { display:block; font-family:'JetBrains Mono',monospace; font-size:.62rem; letter-spacing:.12em; color:var(--muted); }
.telem b { display:block; font-size:.95rem; color:#f1f5f9; margin-top:.1rem; }
.telem b.c { color:var(--cyan); }

/* ---------- Step headers ---------- */
.step-tag { display:inline-flex; align-items:center; gap:.5rem; font-family:'JetBrains Mono',monospace; font-size:.7rem; font-weight:700; letter-spacing:.14em; color:var(--cyan); text-transform:uppercase; margin:.2rem 0 .1rem; }
.step-tag::before { content:""; width:22px; height:2px; background:linear-gradient(90deg,var(--cyan),transparent); }
.step-title { font-size:1.3rem; font-weight:700; color:#f8fafc; margin-bottom:.8rem; letter-spacing:-.01em; }

/* ---------- Cards ---------- */
.glass-card { background:var(--panel); backdrop-filter:blur(12px); border:1px solid var(--line); border-radius:16px; padding:1.25rem 1.4rem; margin-bottom:1rem;
  box-shadow:0 10px 25px -10px rgba(0,0,0,.5); animation:fadeUp .45s ease both; }
.empty { text-align:center; padding:2.2rem 1.4rem; border-style:dashed; border-color:rgba(56,189,248,.28); }
.empty .big { font-size:2.2rem; margin-bottom:.4rem; }
.empty b { font-size:1.05rem; color:#f8fafc; }
.empty span { display:block; color:var(--muted); font-size:.9rem; margin-top:.3rem; }

/* ---------- Verdict ---------- */
.verdict-hud { position:relative; background:linear-gradient(145deg, rgba(15,23,42,.96), rgba(15,23,42,.72));
  border:1px solid var(--c); border-radius:18px; padding:1.25rem 1.5rem; margin-bottom:.4rem;
  box-shadow:0 0 38px -12px var(--c), inset 0 0 40px -30px var(--c); animation:fadeUp .45s ease both; }
.verdict-hud::before { content:""; position:absolute; left:0; top:14px; bottom:14px; width:5px; border-radius:0 6px 6px 0; background:var(--c); }
.verdict-header { display:flex; justify-content:space-between; align-items:center; gap:.6rem; flex-wrap:wrap; }
.verdict-lbl { font-family:'JetBrains Mono',monospace; font-size:.72rem; text-transform:uppercase; letter-spacing:.1em; color:var(--muted); }
.verdict-badge { font-family:'JetBrains Mono',monospace; font-size:.72rem; font-weight:700; padding:.22rem .65rem; border-radius:99px; background:rgba(255,255,255,.05); color:var(--c); border:1px solid var(--c); }
.verdict-main { display:flex; align-items:center; gap:1rem; margin-top:.7rem; }
.verdict-icon { flex:0 0 auto; width:54px; height:54px; border-radius:50%; display:flex; align-items:center; justify-content:center;
  font-size:1.5rem; font-weight:800; color:var(--c); border:2px solid var(--c); background:rgba(255,255,255,.03); animation:ring 2.4s infinite; }
.verdict-big { font-size:2.15rem; font-weight:800; color:var(--c); letter-spacing:-.025em; line-height:1.1; }
.verdict-sub { color:#cbd5e1; font-size:.88rem; margin-top:.25rem; }

/* ---------- KPI tiles ---------- */
.kpi-grid { display:grid; grid-template-columns:repeat(var(--n,3),1fr); gap:.75rem; margin:.4rem 0 .6rem; }
.kpi-box { position:relative; overflow:hidden; background:rgba(15,23,42,.75); border:1px solid var(--line); border-radius:14px; padding:.85rem 1rem; text-align:left; animation:fadeUp .5s ease both; transition:transform .2s, border-color .2s; }
.kpi-box:hover { transform:translateY(-2px); border-color:var(--k); }
.kpi-box::after { content:""; position:absolute; left:0; right:0; bottom:0; height:2px; background:var(--k); opacity:.7; }
.kpi-title { font-family:'JetBrains Mono',monospace; font-size:.66rem; letter-spacing:.08em; color:var(--muted); text-transform:uppercase; }
.kpi-val { font-size:1.5rem; font-weight:800; margin-top:.15rem; color:var(--k); letter-spacing:-.02em; }
.kpi-sub { font-size:.72rem; color:var(--muted); margin-top:.05rem; }

/* ---------- Pills ---------- */
.pill { display:flex; align-items:center; gap:.5rem; padding:.34rem .75rem; border-radius:10px; font-size:.8rem; font-weight:600; margin-bottom:.4rem; }
.pill i { width:8px; height:8px; border-radius:50%; display:inline-block; }
.pill.ok  { background:rgba(16,185,129,.10); color:var(--green); border:1px solid rgba(16,185,129,.25); }
.pill.ok i { background:var(--green); animation:pulseDot 2s infinite; }
.pill.off { background:rgba(244,63,94,.08); color:var(--red); border:1px solid rgba(244,63,94,.22); }
.pill.off i { background:var(--red); }

/* ---------- Tabs ---------- */
div[data-baseweb="tab-list"] { gap:6px; background:rgba(15,23,42,.65); padding:6px; border-radius:16px; border:1px solid var(--line); margin-bottom:1rem; flex-wrap:wrap; }
button[data-baseweb="tab"] { border-radius:11px !important; padding:.55rem 1.05rem !important; background:transparent !important; color:var(--muted) !important; font-weight:600 !important; font-size:.9rem !important; transition:all .2s; }
button[data-baseweb="tab"]:hover { color:#fff !important; background:rgba(148,163,184,.08) !important; }
button[data-baseweb="tab"][aria-selected="true"] { color:#fff !important; background:linear-gradient(135deg, rgba(56,189,248,.20), rgba(129,140,248,.20)) !important; box-shadow:inset 0 0 0 1px rgba(56,189,248,.45); }
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display:none !important; }

/* ---------- Widgets ---------- */
section[data-testid="stFileUploaderDropzone"], div[data-testid="stFileUploaderDropzone"] { background:rgba(15,23,42,.6); border:1.5px dashed rgba(56,189,248,.35); border-radius:14px; transition:all .2s; }
section[data-testid="stFileUploaderDropzone"]:hover, div[data-testid="stFileUploaderDropzone"]:hover { border-color:var(--cyan); background:rgba(56,189,248,.06); }
button[kind="primary"], button[data-testid="stBaseButton-primary"] { background:linear-gradient(135deg,#0ea5e9,#6366f1) !important; border:0 !important; font-weight:700 !important; border-radius:12px !important; box-shadow:0 10px 24px -10px rgba(99,102,241,.9); transition:transform .15s, box-shadow .15s; }
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover { transform:translateY(-1px); box-shadow:0 14px 30px -10px rgba(99,102,241,1); }
div[data-testid="stMetric"] { background:rgba(15,23,42,.6); border:1px solid var(--line); border-radius:12px; padding:.7rem .9rem; }
div[data-testid="stMetricLabel"] p { font-family:'JetBrains Mono',monospace; font-size:.7rem; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); }
div[data-testid="stImage"] img { border-radius:14px; border:1px solid var(--line); }
div[data-testid="stPlotlyChart"] { background:rgba(15,23,42,.55); border:1px solid var(--line); border-radius:16px; padding:.4rem; }
hr { border-color:var(--line) !important; }

/* ---------- Pipeline / architecture ---------- */
.flow { display:grid; grid-template-columns:repeat(4,1fr); gap:1.4rem; }
.flow-step { position:relative; background:rgba(15,23,42,.72); border:1px solid rgba(56,189,248,.18); border-radius:16px; padding:1.25rem; transition:transform .25s, border-color .25s, box-shadow .25s; animation:fadeUp .5s ease both; }
.flow-step:hover { transform:translateY(-5px); border-color:var(--cyan); box-shadow:0 18px 36px -18px rgba(56,189,248,.55); }
.flow-step:not(:last-child)::after { content:"➜"; position:absolute; right:-1.25rem; top:50%; transform:translateY(-50%); color:var(--cyan); font-size:1.05rem; opacity:.8; }
.flow-num { width:34px; height:34px; border-radius:10px; display:flex; align-items:center; justify-content:center; font-family:'JetBrains Mono',monospace; font-weight:700; font-size:.85rem;
  color:#fff; background:linear-gradient(135deg,#0ea5e9,#6366f1); margin-bottom:.7rem; }
.arch-tag { font-family:'JetBrains Mono',monospace; font-size:.68rem; color:var(--cyan); font-weight:700; letter-spacing:.1em; }
.arch-name { font-size:1.12rem; font-weight:700; color:#f8fafc; margin:.2rem 0 .5rem; }
.arch-desc { font-size:.86rem; color:var(--muted); line-height:1.55; }
.zoo { display:grid; grid-template-columns:repeat(3,1fr); gap:1.1rem; }
.zoo-card { position:relative; overflow:hidden; background:rgba(15,23,42,.72); border:1px solid var(--line); border-radius:16px; padding:1.3rem; transition:transform .25s, border-color .25s; animation:fadeUp .5s ease both; }
.zoo-card:hover { transform:translateY(-4px); border-color:var(--a); }
.zoo-card::before { content:""; position:absolute; top:0; left:0; right:0; height:3px; background:var(--a); }
.zoo-icon { font-size:1.7rem; color:var(--a); }
.chips { display:flex; gap:.5rem; flex-wrap:wrap; margin-top:.4rem; }
.chip { font-family:'JetBrains Mono',monospace; font-size:.72rem; padding:.3rem .7rem; border-radius:99px; border:1px solid var(--line); background:rgba(15,23,42,.7); color:#cbd5e1; }
.foot { text-align:center; color:#64748b; font-size:.75rem; margin-top:2.5rem; font-family:'JetBrains Mono',monospace; letter-spacing:.06em; }
@media (max-width: 900px) { .flow, .zoo { grid-template-columns:1fr; } .flow-step::after { display:none; } }
</style>
"""
for _k, _v in {"%GREEN%": GREEN, "%RED%": RED, "%AMBER%": AMBER, "%CYAN%": CYAN, "%INDIGO%": INDIGO}.items():
    CSS = CSS.replace(_k, _v)

PLOT_CFG = {"displaylogo": False, "displayModeBar": "hover",
            "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}


# --------------------------------------------------------------------------- resources
@st.cache_resource(show_spinner=False)
def load_detector(margin: float = 0.2):
    return FaceDetector(margin=margin)


@st.cache_resource(show_spinner=False)
def load_model(display_name: str):
    cfg = MODEL_CONFIGS[display_name]
    path, key, note = os.path.join(MODELS_DIR, cfg["file"]), cfg["key"], None

    if not os.path.exists(path) and cfg["fallback"]:
        fb_file, fb_key = cfg["fallback"]
        fb_path = os.path.join(MODELS_DIR, fb_file)
        if os.path.exists(fb_path):
            path, key = fb_path, fb_key
            note = f"`{cfg['file']}` not found — running **{fb_key}** fallback checkpoint."

    if not os.path.exists(path):
        return None, None, f"No checkpoint found for {display_name}. Train it: `python src/train.py --model {cfg['key']}`"
    try:
        return load_checkpoint(key, path, DEVICE), note, None
    except Exception as exc:
        return None, None, f"Could not load `{os.path.basename(path)}`: {exc}"


def available_models():
    return [n for n in MODEL_CONFIGS if load_model(n)[0] is not None]


# --------------------------------------------------------------------------- inference
def _arr_key(arr: np.ndarray) -> str:
    return hashlib.md5(arr.tobytes()).hexdigest()


def crop_face(image_bgr: np.ndarray, already_cropped: bool = False, margin: float = 0.2):
    """already_cropped=True: the image is a face crop like the training data, so only centre-crop it
    to a square and resize to 224x224 (exactly what training did). Otherwise detect + crop the face."""
    if already_cropped:
        h, w = image_bgr.shape[:2]
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        sq = image_bgr[y0:y0 + s, x0:x0 + s]
        interp = cv2.INTER_AREA if s > 224 else cv2.INTER_CUBIC
        return cv2.cvtColor(cv2.resize(sq, (224, 224), interpolation=interp), cv2.COLOR_BGR2RGB)
    face = load_detector(margin).detect_and_crop(image_bgr)
    return None if face is None else cv2.cvtColor(face, cv2.COLOR_BGR2RGB)


def prep_settings():
    return bool(st.session_state.get("already_cropped", False)), float(st.session_state.get("prep_margin", 0.2))


def score_face(display_name: str, face_rgb: np.ndarray) -> float:
    cache = st.session_state.setdefault("_score_cache", {})
    k = (display_name, _arr_key(face_rgb))
    if k not in cache:
        model = load_model(display_name)[0]
        tensor = frame_transform(face_rgb).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            cache[k] = float(F.softmax(model(tensor), dim=1)[0, 1].item())
    return cache[k]


def explain_face(display_name: str, face_rgb: np.ndarray):
    """Returns (overlay, raw_cam, predicted_class). Raw CAM feeds the region-attention heatmap."""
    cache = st.session_state.setdefault("_cam_cache", {})
    k = (display_name, _arr_key(face_rgb))
    if k not in cache:
        model = load_model(display_name)[0]
        tensor = frame_transform(face_rgb).unsqueeze(0).to(DEVICE)
        overlay, cam, cls = generate_gradcam(model, face_rgb, tensor, DEVICE)
        cache[k] = (overlay, cam, cls)
    return cache[k]


def decide(fake_prob: float, threshold: float):
    label = "Synthetic / Fake" if fake_prob > threshold else "Authentic / Real"
    short_label = "Fake" if fake_prob > threshold else "Real"
    conf = fake_prob if short_label == "Fake" else 1.0 - fake_prob
    inconclusive = abs(fake_prob - threshold) < 0.10
    return label, short_label, conf, inconclusive


def verdict_color(p: float, thr: float) -> str:
    return AMBER if abs(p - thr) < 0.10 else (RED if p > thr else GREEN)


# --------------------------------------------------------------------------- chart helpers
def rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{a})"


def style_fig(fig, height=320, **kw):
    layout = dict(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#cbd5e1", size=12),
        margin=dict(l=14, r=14, t=40, b=14),
        hoverlabel=dict(bgcolor="#0b1220", bordercolor="#334155",
                        font=dict(family="JetBrains Mono, monospace", size=12, color="#e2e8f0")),
    )
    title = dict(font=dict(size=13, color="#94a3b8", family="JetBrains Mono, monospace"), x=0.02)
    title.update(kw.pop("title", {}) or {})
    layout["title"] = title
    layout.update(kw)                      # caller overrides (margin, hovermode, legend, ...)
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.2)", linecolor="rgba(148,163,184,.2)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.2)", linecolor="rgba(148,163,184,.2)")
    return fig


def show_plot(fig, key: str, config=None):
    cfg = config or PLOT_CFG
    try:
        st.plotly_chart(fig, key=key, config=cfg, **FULL)
    except Exception:
        st.plotly_chart(fig, key=key, config=cfg, use_container_width=True)


def gauge_chart(p: float, thr: float, title="P(FAKE)", height=270):
    color = verdict_color(p, thr)
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=p * 100,
        number=dict(suffix="%", valueformat=".1f", font=dict(size=46, color=color, family="Inter")),
        delta=dict(reference=thr * 100, valueformat=".1f", suffix=" pts vs cutoff", font=dict(size=13),
                   increasing=dict(color=RED), decreasing=dict(color=GREEN)),
        title=dict(text=title, font=dict(size=12, color="#94a3b8", family="JetBrains Mono")),
        gauge=dict(
            axis=dict(range=[0, 100], tickwidth=1, tickcolor="#475569", ticksuffix="%", tickfont=dict(size=10)),
            bar=dict(color=color, thickness=0.26), bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[dict(range=[0, thr * 100], color=rgba(GREEN, .20)),
                   dict(range=[thr * 100, 100], color=rgba(RED, .20))],
            threshold=dict(line=dict(color="#ffffff", width=3), thickness=0.9, value=thr * 100)),
    ))
    style_fig(fig, height=height, margin=dict(l=24, r=24, t=50, b=8))
    return fig


def image_figure(img_rgb: np.ndarray, height=460):
    h, w = img_rgb.shape[:2]
    scale = 900 / max(h, w)
    if scale < 1:
        img_rgb = cv2.resize(img_rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    fig = px.imshow(img_rgb)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    style_fig(fig, height=height, margin=dict(l=0, r=0, t=0, b=0), dragmode="pan")
    return fig


def region_attention(cam):
    """4 face bands x 3 columns of Grad-CAM energy (% of total). Returns None if the map is unusable."""
    try:
        c = np.squeeze(np.asarray(cam, dtype=np.float32))
        if c.ndim != 2:
            return None
        c = np.clip(cv2.resize(c, (224, 224)), 0, None)
        total = float(c.sum())
        if total <= 0:
            return None
        grid = np.zeros((len(FACE_ZONES), 3), dtype=np.float32)
        for i, (_, a, b) in enumerate(FACE_ZONES):
            band = c[int(a * 224):int(b * 224)]
            for j in range(3):
                grid[i, j] = band[:, int(j * 224 / 3):int((j + 1) * 224 / 3)].sum() / total * 100
        return grid
    except Exception:
        return None


def attention_heatmap(grid: np.ndarray):
    names = [z[0] for z in FACE_ZONES]
    fig = go.Figure(go.Heatmap(
        z=grid, x=["Left", "Center", "Right"], y=names, xgap=3, ygap=3,
        colorscale=[[0, "#0f172a"], [0.35, "#1e3a5f"], [0.7, "#f59e0b"], [1, "#f43f5e"]],
        text=[[f"{v:.0f}%" for v in row] for row in grid], texttemplate="%{text}",
        textfont=dict(family="JetBrains Mono", size=13, color="#fff"),
        hovertemplate="<b>%{y} · %{x}</b><br>%{z:.1f}% of model attention<extra></extra>",
        colorbar=dict(title=dict(text="% attn", font=dict(size=10)), thickness=10, len=0.8, tickfont=dict(size=10)),
    ))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="top")
    style_fig(fig, height=330, title=dict(text="ATTENTION BY FACIAL REGION"), margin=dict(l=10, r=10, t=60, b=10))
    return fig


def compare_bar(names, probs, thr):
    colors = [verdict_color(p, thr) for p in probs]
    fig = go.Figure(go.Bar(
        y=names, x=[p * 100 for p in probs], orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{p * 100:.1f}%" for p in probs], textposition="outside", cliponaxis=False,
        textfont=dict(family="JetBrains Mono", size=12),
        hovertemplate="<b>%{y}</b><br>P(fake) = %{x:.1f}%<extra></extra>"))
    fig.add_vrect(x0=max(0, (thr - .10) * 100), x1=min(100, (thr + .10) * 100),
                  fillcolor=rgba(AMBER, .10), line_width=0,
                  annotation_text="inconclusive", annotation_position="top left",
                  annotation_font=dict(size=10, color=AMBER))
    fig.add_vline(x=thr * 100, line=dict(color="#fff", width=1.8, dash="dash"))
    fig.update_xaxes(range=[0, 108], ticksuffix="%", title="P(fake)")
    fig.update_yaxes(autorange="reversed")
    style_fig(fig, height=300, title=dict(text="FAKE PROBABILITY BY MODEL"), bargap=0.42)
    return fig


def compare_radar(names, probs, thr):
    th = names + [names[0]]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=[thr * 100] * len(th), theta=th, mode="lines", name="cutoff",
                                  line=dict(color="#fff", width=1.5, dash="dash"), hoverinfo="skip"))
    fig.add_trace(go.Scatterpolar(
        r=[p * 100 for p in probs] + [probs[0] * 100], theta=th, fill="toself", name="P(fake)",
        fillcolor=rgba(RED, .22), line=dict(color=RED, width=2.5), marker=dict(size=9, color=RED),
        hovertemplate="<b>%{theta}</b><br>P(fake) = %{r:.1f}%<extra></extra>"))
    fig.update_layout(polar=dict(
        bgcolor="rgba(0,0,0,0)",
        radialaxis=dict(range=[0, 100], ticksuffix="%", gridcolor="rgba(148,163,184,.18)", tickfont=dict(size=9), angle=90),
        angularaxis=dict(gridcolor="rgba(148,163,184,.18)", tickfont=dict(size=11))),
        legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"))
    style_fig(fig, height=330, title=dict(text="CONSENSUS RADAR"), margin=dict(l=40, r=40, t=50, b=30))
    return fig


def timeline_figure(frs, thr, sel=None):
    t = [r["time_sec"] for r in frs]
    p = [r["fake_probability"] * 100 for r in frs]
    fig = go.Figure()
    fig.add_hrect(y0=thr * 100, y1=100, fillcolor=rgba(RED, .07), line_width=0)
    fig.add_hrect(y0=0, y1=thr * 100, fillcolor=rgba(GREEN, .05), line_width=0)
    fig.add_trace(go.Scatter(x=t, y=p, mode="lines", line=dict(width=0), fill="tozeroy",
                             fillcolor=rgba(CYAN, .13), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=t, y=p, mode="lines+markers", name="P(fake)", line=dict(color=CYAN, width=3),
        marker=dict(size=10, color=[RED if v > thr * 100 else GREEN for v in p], line=dict(color="#0b1120", width=2)),
        customdata=[("FLAGGED" if v > thr * 100 else "ok") for v in p],
        hovertemplate="<b>t = %{x:.2f}s</b><br>P(fake) = %{y:.1f}%<br>%{customdata}<extra></extra>"))
    fig.add_hline(y=thr * 100, line=dict(color="#fff", width=1.5, dash="dash"),
                  annotation_text=f"cutoff {thr * 100:.0f}%", annotation_position="top left",
                  annotation_font=dict(size=11, color="#e2e8f0"))
    if sel is not None:
        fig.add_trace(go.Scatter(x=[t[sel]], y=[p[sel]], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=24, color="rgba(0,0,0,0)", line=dict(color="#fff", width=3))))
    fig.update_yaxes(range=[0, 104], ticksuffix="%", title="P(fake)")
    fig.update_xaxes(title="Time (s)")
    style_fig(fig, height=360, title=dict(text="MANIPULATION PROBABILITY OVER TIME  ·  red dot = above cutoff"),
              hovermode="closest", showlegend=False)
    return fig


def histogram_figure(frs, thr):
    p = [r["fake_probability"] * 100 for r in frs]
    fig = go.Figure(go.Histogram(
        x=p, xbins=dict(start=0, end=100, size=10), marker=dict(color=rgba(INDIGO, .85), line=dict(color="#0b1120", width=1.5)),
        hovertemplate="%{x}% bin<br>%{y} frame(s)<extra></extra>"))
    fig.add_vline(x=thr * 100, line=dict(color="#fff", width=1.5, dash="dash"))
    fig.update_xaxes(range=[0, 100], ticksuffix="%", title="P(fake)")
    fig.update_yaxes(title="frames", dtick=1)
    style_fig(fig, height=300, title=dict(text="SCORE DISTRIBUTION"), bargap=0.06)
    return fig


# --------------------------------------------------------------------------- UI helpers
def step_header(step_num: str, title: str):
    st.markdown(f'<div class="step-tag">STEP {step_num}</div><div class="step-title">{title}</div>',
                unsafe_allow_html=True)


def empty_state(icon: str, title: str, text: str):
    st.markdown(f'<div class="glass-card empty"><div class="big">{icon}</div><b>{title}</b><span>{text}</span></div>',
                unsafe_allow_html=True)


def verdict_card(title: str, fake_prob: float, threshold: float, extra: str = ""):
    label, _, conf, inconclusive = decide(fake_prob, threshold)
    color = verdict_color(fake_prob, threshold)
    icon = "!" if inconclusive else ("✕" if fake_prob > threshold else "✓")
    badge = "INCONCLUSIVE ZONE" if inconclusive else f"{conf * 100:.1f}% CONFIDENCE"
    note = ("Score sits within ±10% of threshold — manual inspection advised."
            if inconclusive else f"Model score: <b>{conf * 100:.1f}%</b> (an uncalibrated probability, not proof).")
    st.markdown(
        f'<div class="verdict-hud" style="--c:{color}">'
        f'<div class="verdict-header"><span class="verdict-lbl">{title}</span><span class="verdict-badge">{badge}</span></div>'
        f'<div class="verdict-main"><div class="verdict-icon">{icon}</div>'
        f'<div><div class="verdict-big">{label.upper()}</div><div class="verdict-sub">{note}{extra}</div></div></div></div>',
        unsafe_allow_html=True)


def kpi_row(items):
    """items: list of (title, value, color, subtitle)"""
    boxes = "".join(
        f'<div class="kpi-box" style="--k:{c}"><div class="kpi-title">{t}</div>'
        f'<div class="kpi-val">{v}</div><div class="kpi-sub">{s}</div></div>' for t, v, c, s in items)
    st.markdown(f'<div class="kpi-grid" style="--n:{len(items)}">{boxes}</div>', unsafe_allow_html=True)


def render_kpis(fake_prob: float, threshold: float):
    kpi_row([
        ("Authenticity · P(Real)", f"{(1 - fake_prob) * 100:.1f}%", GREEN, "likelihood face is genuine"),
        ("Manipulation · P(Fake)", f"{fake_prob * 100:.1f}%", RED, "likelihood face is synthetic"),
        ("Cutoff Threshold", f"{threshold:.2f}", CYAN, f"margin {abs(fake_prob - threshold) * 100:.1f} pts"),
    ])


def list_samples(folder: str, exts):
    d = os.path.join(BASE_DIR, folder)
    if not os.path.isdir(d):
        return {}
    return {f: os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith(exts)}


def model_status_pills():
    html = ""
    for name in MODEL_CONFIGS:
        ok = load_model(name)[0] is not None
        html += f'<div class="pill {"ok" if ok else "off"}"><i></i>{name}<span style="margin-left:auto;opacity:.7;font-size:.7rem">{"READY" if ok else "MISSING"}</span></div>'
    return html


LOGO_SVG = (
    '<svg viewBox="0 0 48 48" width="%d" height="%d" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#38bdf8"/>'
    '<stop offset="1" stop-color="#818cf8"/></linearGradient></defs>'
    '<path d="M24 4 L40 10 V23 C40 33 33 40 24 44 C15 40 8 33 8 23 V10 Z" fill="rgba(56,189,248,0.12)" '
    'stroke="url(#lg)" stroke-width="2.2" stroke-linejoin="round"/>'
    '<circle cx="24" cy="21" r="5" fill="none" stroke="url(#lg)" stroke-width="2.2"/>'
    '<path d="M15 33 C17 27 31 27 33 33" fill="none" stroke="url(#lg)" stroke-width="2.2" stroke-linecap="round"/>'
    '</svg>')


# --------------------------------------------------------------------------- sidebar
def sidebar():
    with st.sidebar:
        st.markdown(
            f'<div class="brand">{LOGO_SVG % (40, 40)}<div><div class="brand-name">Deepfake Shield</div>'
            f'<div class="brand-sub">FORENSICS SUITE</div></div></div>', unsafe_allow_html=True)
        st.caption("AI Media Forensics & Explainability")
        st.divider()

        models_ready = available_models()
        if not models_ready:
            st.error("No trained checkpoints found in `models/`.")
            st.code("python src/train.py --model all", language="bash")
            st.stop()

        st.markdown('<div class="side-h">Neural backbone</div>', unsafe_allow_html=True)
        model_name = st.selectbox("Active Neural Backbone", models_ready, label_visibility="collapsed")
        cfg = MODEL_CONFIGS[model_name]
        st.caption(f"**{cfg['tag']}** · {cfg['desc']}")
        _, note, _ = load_model(model_name)
        if note:
            st.warning(note)

        st.markdown('<div class="side-h">Calibration</div>', unsafe_allow_html=True)
        threshold = st.slider(
            "Fake Decision Threshold", 0.05, 0.95, 0.50, 0.05,
            help="Lower threshold = higher sensitivity to subtle fakes, higher false-positive risk.")
        st.slider("Face crop margin", 0.0, 1.0, 0.2, 0.1, key="prep_margin",
                  help="The detector box is tight. The 140k dataset shows more forehead and hair, so try 0.4-0.6. "
                       "Use the diagnose script to find the best value.")
        show_cam = st.toggle("Grad-CAM Visual Attribution", value=True,
                             help="Overlays spatial activation heatmaps showing where the CNN focused.")

        st.markdown('<div class="side-h">Loaded checkpoints</div>', unsafe_allow_html=True)
        st.markdown(model_status_pills(), unsafe_allow_html=True)

        st.divider()
        with st.expander("⚠️ Forensic Disclaimer"):
            st.markdown(
                "- **Probabilistic Aid:** Outputs indicate statistical similarity to training artifacts, not legal proof.\n"
                "- **Domain Shift:** Social media re-compression and unseen generators can lower confidence.\n"
                "- **Human-in-the-Loop:** Always cross-check across all three models in the **Compare** tab.")
    return model_name, threshold, show_cam


# --------------------------------------------------------------------------- tabs
def tab_image(model_name, threshold, show_cam):
    samples = list_samples("test_images", (".jpg", ".jpeg", ".png"))
    left, right = st.columns([1, 1.2], gap="large")

    with left:
        step_header("01", "Input Media")
        options = ["Upload your own image"] + [f"Sample · {n}" for n in samples]
        choice = st.selectbox("Source", options, label_visibility="collapsed")
        image_bgr, src_name = None, None
        if choice == "Upload your own image":
            up = st.file_uploader("Upload JPG or PNG with a visible face", type=["jpg", "jpeg", "png"])
            if up is not None:
                image_bgr = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
                src_name = up.name
        else:
            name = choice.replace("Sample · ", "")
            image_bgr, src_name = cv2.imread(samples[name]), name

        if image_bgr is None:
            st.session_state.pop("current_image", None)
            empty_state("🧑‍💻", "Ready for Inspection",
                        "Upload a portrait or pick a sample to extract the face ROI, score manipulation probability "
                        "and explore the Grad-CAM heatmap.")
            return

        st.session_state["current_image"] = (src_name, image_bgr)
        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption=f"Source: {src_name}", **FULL)

    with right:
        step_header("02", "Forensic Verdict")
        already_cropped = st.checkbox(
            "Skip face detection (image is already a cropped face)",
            value=False, key="already_cropped",
            help="Enable this when testing images directly from the 140k dataset or close-up portraits."
        )
        face_rgb = crop_face(image_bgr, *prep_settings())

        if face_rgb is None:
            st.warning("No face detected. Use a clearer, front-facing photo.")
            return
        with st.spinner(f"Running {model_name} inference…"):
            fake_prob = score_face(model_name, face_rgb)

        verdict_card(f"DIAGNOSTIC · {model_name}", fake_prob, threshold)
        show_plot(gauge_chart(fake_prob, threshold), key="img_gauge")
        render_kpis(fake_prob, threshold)

    st.divider()
    step_header("03", "Interactive Explainability Lab")
    vcol, rcol = st.columns([1.15, 1], gap="large")

    overlay = cam = None
    cls = None
    if show_cam:
        overlay, cam, cls = explain_face(model_name, face_rgb)

    with vcol:
        modes = ["Original frame", "Aligned crop"] + (["Grad-CAM overlay"] if show_cam else [])
        view = st.radio("Inspector view", modes, horizontal=True)
        if view == "Original frame":
            shown = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            cap = "Scroll to zoom · drag to pan · hover for pixel values"
        elif view == "Aligned crop":
            shown = face_rgb
            cap = "Aligned face crop (224×224) that the CNN actually sees"
        else:
            alpha = st.slider("Heatmap intensity", 0.0, 1.0, 1.0, 0.1,
                              help="0 = clean face, 1 = full Grad-CAM overlay")
            ov = np.asarray(overlay)
            if ov.dtype != np.uint8:
                ov = np.clip(ov * 255 if ov.max() <= 1.0 else ov, 0, 255).astype(np.uint8)
            if ov.shape[:2] != face_rgb.shape[:2]:
                ov = cv2.resize(ov, (face_rgb.shape[1], face_rgb.shape[0]))
            shown = cv2.addWeighted(face_rgb, 1 - alpha, ov, alpha, 0)
            evidence = "Synthetic / Fake" if cls == 1 else "Authentic / Real"
            cap = f"Grad-CAM focus · evidence for **{evidence}** — red/yellow = strongest influence"
        show_plot(image_figure(shown), key="img_inspector",
                  config={**PLOT_CFG, "scrollZoom": True, "displayModeBar": True})
        st.caption(cap)

    with rcol:
        if not show_cam:
            empty_state("🔥", "Grad-CAM is off", "Enable <b>Grad-CAM Visual Attribution</b> in the sidebar to see "
                        "which facial regions drive the verdict.")
        else:
            grid = region_attention(cam)
            if grid is None:
                st.info("Region analysis unavailable for this Grad-CAM output.")
            else:
                show_plot(attention_heatmap(grid), key="img_attn")
                zi, zj = np.unravel_index(int(np.argmax(grid)), grid.shape)
                zone, side = FACE_ZONES[zi][0], ["left", "center", "right"][zj]
                band = grid.sum(axis=1)
                kpi_row([
                    ("Peak region", zone, AMBER, f"{side} side · {grid[zi, zj]:.0f}% of attention"),
                    ("Dominant band", f"{band.max():.0f}%", CYAN, FACE_ZONES[int(band.argmax())][0]),
                ])
                st.caption("Zones are approximate horizontal bands of the aligned crop; values are the share of "
                           "Grad-CAM energy in each cell.")


def tab_compare(threshold):
    step_header("01", "Multi-Model Consensus Check")
    cur = st.session_state.get("current_image")
    if cur is None:
        empty_state("⚖️", "No image loaded", "Load an image in the <b>Image Screening</b> tab first to benchmark "
                    "all models side-by-side.")
        return
    name, image_bgr = cur
    face_rgb = crop_face(image_bgr, *prep_settings())
    if face_rgb is None:
        st.warning("No face detected in the active image.")
        return

    names, probs, rows = [], [], []
    for m in available_models():
        p = score_face(m, face_rgb)
        _, short_label, conf, inc = decide(p, threshold)
        names.append(m)
        probs.append(p)
        rows.append({
            "Model Architecture": m,
            "Fake Probability": round(p * 100, 1),
            "Confidence": f"{conf * 100:.1f}%",
            "Verdict": "Inconclusive" if inc else short_label,
        })
    df = pd.DataFrame(rows)

    left, right = st.columns([1, 1.6], gap="large")
    with left:
        st.image(face_rgb, caption=f"Target ROI · {name}", **FULL)
    with right:
        verdicts = {r["Verdict"] for r in rows}
        if len(verdicts) == 1:
            st.success(f"**Unanimous Consensus:** All {len(rows)} architectures classify this face as **{rows[0]['Verdict']}**.")
        else:
            st.warning("**Model Split:** Architectures disagree on this sample — inspect Grad-CAM heatmaps before deciding.")
        show_plot(compare_bar(names, probs, threshold), key="cmp_bar")

    spread = (max(probs) - min(probs)) * 100
    kpi_row([
        ("Mean P(fake)", f"{np.mean(probs) * 100:.1f}%", RED if np.mean(probs) > threshold else GREEN, "across all models"),
        ("Model spread", f"{spread:.1f} pts", AMBER if spread > 25 else CYAN, "max − min disagreement"),
        ("Most suspicious", names[int(np.argmax(probs))], RED, f"{max(probs) * 100:.1f}% fake"),
        ("Most confident real", names[int(np.argmin(probs))], GREEN, f"{min(probs) * 100:.1f}% fake"),
    ])

    st.divider()
    c1, c2 = st.columns([1, 1.2], gap="large")
    with c1:
        if len(names) >= 3:
            show_plot(compare_radar(names, probs, threshold), key="cmp_radar")
        else:
            st.info("Radar view needs at least 3 loaded models.")
    with c2:
        st.markdown("#### Detailed Breakdown")
        st.dataframe(
            df.assign(**{"Fake Probability": df["Fake Probability"].astype(str) + " %"}),
            hide_index=True, **FULL
        )


def tab_video(model_name, threshold):
    samples = list_samples("test_videos", (".mp4", ".mov", ".avi"))
    left, right = st.columns([1, 1.25], gap="large")

    with left:
        step_header("01", "Video Stream Input")
        options = ["Upload your own video"] + [f"Sample · {n}" for n in samples]
        choice = st.selectbox("Source", options, key="vsrc", label_visibility="collapsed")
        video_bytes, video_path = None, None
        if choice == "Upload your own video":
            up = st.file_uploader("Upload MP4 / MOV / AVI", type=["mp4", "mov", "avi"])
            if up is not None:
                video_bytes = up.getvalue()
        else:
            vname = choice.replace("Sample · ", "")
            video_path = samples[vname]
            with open(video_path, "rb") as fh:
                video_bytes = fh.read()

        if video_bytes is None:
            empty_state("🎬", "Awaiting video", "Upload a clip or pick a sample to run temporal frame analysis.")
            return
        st.video(video_bytes)

        with st.expander("⚙️ Temporal Sampling Parameters", expanded=True):
            interval = st.slider("Frame sample interval (sec)", 0.25, 5.0, 1.0, 0.25)
            max_frames = st.slider("Max frames to inspect", 8, 64, 32, 8)
            agg = st.radio("Score aggregation", ["average", "majority"], horizontal=True)
        run = st.button("🔍 Run Video Forensics", type="primary", **FULL)

    key = (hashlib.md5(video_bytes).hexdigest(), model_name, interval, max_frames, agg, threshold, prep_settings()[1])

    with right:
        step_header("02", "Temporal Verdict")
        if run:
            tmp_path = video_path
            tmp_created = False
            if tmp_path is None:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tmp_created = True
                try:
                    tmp.write(video_bytes)
                finally:
                    tmp.close()
                tmp_path = tmp.name
            bar = st.progress(0.0, text="Extracting faces & running frame-by-frame inference…")
            try:
                result = predict_video(tmp_path, load_model(model_name)[0], DEVICE, load_detector(prep_settings()[1]),
                                       frame_interval_sec=interval, aggregation=agg, max_frames=max_frames,
                                       threshold=threshold, progress_cb=lambda f: bar.progress(f))
            finally:
                bar.empty()
                if tmp_created and os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            st.session_state["video_result"] = (key, result)

        stored = st.session_state.get("video_result")
        if not stored or stored[0] != key:
            empty_state("📡", "Awaiting Execution", "Click <b>Run Video Forensics</b> to scan sampled frames "
                        "and plot manipulation spikes across the timeline.")
            return
        result = stored[1]
        if "error" in result:
            st.warning(result["error"])
            return

        extra = (f"<br><span style='font-size:0.82rem;color:#94a3b8;'>"
                 f"Faces detected in {result['num_frames_analyzed']}/{result['num_frames_sampled']} frames · "
                 f"{result['fraction_frames_fake'] * 100:.0f}% exceeded threshold</span>")
        score = result["mean_fake_probability"] if agg == "average" else result["fraction_frames_fake"]
        thr_used = 0.5 if agg == "majority" else threshold
        verdict_card(f"VIDEO DIAGNOSTIC · {model_name}", score, thr_used, extra)
        show_plot(gauge_chart(score, thr_used,
                              title="MEAN P(FAKE)" if agg == "average" else "FRACTION OF FRAMES FLAGGED"),
                  key="vid_gauge")

    frs = result["frame_results"]
    probs = [r["fake_probability"] for r in frs]
    peak_i = int(np.argmax(probs))
    kpi_row([
        ("Frames analysed", f"{result['num_frames_analyzed']}", CYAN, f"of {result['num_frames_sampled']} sampled"),
        ("Flagged frames", f"{result['fraction_frames_fake'] * 100:.0f}%", RED if result["fraction_frames_fake"] > 0.5 else GREEN,
         "above cutoff"),
        ("Peak P(fake)", f"{max(probs) * 100:.1f}%", AMBER, f"at t = {frs[peak_i]['time_sec']:.1f}s"),
        ("Lowest P(fake)", f"{min(probs) * 100:.1f}%", GREEN, f"at t = {frs[int(np.argmin(probs))]['time_sec']:.1f}s"),
    ])

    st.divider()
    step_header("03", "Interactive Manipulation Timeline")
    sel = 0
    if len(frs) > 1:
        sel = st.select_slider("Scrub through analysed frames", options=list(range(len(frs))), value=peak_i,
                               format_func=lambda i: f"t = {frs[i]['time_sec']:.1f}s")
    show_plot(timeline_figure(frs, threshold, sel), key="vid_timeline")

    c1, c2 = st.columns([1, 1.3], gap="large")
    with c1:
        r = frs[sel]
        st.image(cv2.cvtColor(r["face"], cv2.COLOR_BGR2RGB), **FULL,
                 caption=f"Selected frame · t = {r['time_sec']:.1f}s · {r['fake_probability'] * 100:.0f}% Fake")
    with c2:
        show_plot(histogram_figure(frs, threshold), key="vid_hist")

    st.markdown("#### Highest-Risk Frames")
    top = sorted(frs, key=lambda r: r["fake_probability"], reverse=True)[:4]
    cols = st.columns(len(top))
    for col, r in zip(cols, top):
        col.image(cv2.cvtColor(r["face"], cv2.COLOR_BGR2RGB), **FULL,
                  caption=f"t = {r['time_sec']:.1f}s · {r['fake_probability'] * 100:.0f}% Fake")


def parse_report(path: str):
    if not os.path.exists(path):
        return None
    text = open(path, encoding="utf-8", errors="ignore").read()
    grab = lambda k: (re.search(rf"{k}:\s+([\d.]+)%", text) or [None, None])[1]
    support = {c: int(m.group(1)) for c in ("Real", "Fake")
               if (m := re.search(rf"^\s*{c}\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+(\d+)", text, re.M))}
    return {"acc": grab("Accuracy"), "f1": grab("F1-Score"), "support": support}


def benchmark_figure(names, accs, f1s):
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Accuracy", x=names, y=accs, marker=dict(color=CYAN), text=[f"{v:.1f}%" for v in accs],
                         textposition="outside", cliponaxis=False,
                         hovertemplate="<b>%{x}</b><br>Accuracy %{y:.2f}%<extra></extra>"))
    fig.add_trace(go.Bar(name="F1 (Fake)", x=names, y=f1s, marker=dict(color=INDIGO), text=[f"{v:.1f}%" for v in f1s],
                         textposition="outside", cliponaxis=False,
                         hovertemplate="<b>%{x}</b><br>F1 %{y:.2f}%<extra></extra>"))
    lo = max(0, min(accs + f1s) - 8)
    fig.update_yaxes(range=[lo, 104], ticksuffix="%")
    style_fig(fig, height=340, title=dict(text="CROSS-ARCHITECTURE BENCHMARK  ·  y-axis truncated"),
              barmode="group", bargap=0.35, bargroupgap=0.08,
              legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
    return fig


def support_figure(name, sup):
    fig = go.Figure(go.Pie(labels=["Real", "Fake"], values=[sup.get("Real", 0), sup.get("Fake", 0)], hole=0.62,
                           marker=dict(colors=[GREEN, RED], line=dict(color="#0b1120", width=3)),
                           textinfo="label+percent", textfont=dict(size=11),
                           hovertemplate="%{label}: %{value} images<extra></extra>"))
    style_fig(fig, height=210, margin=dict(l=4, r=4, t=4, b=4), showlegend=False)
    return fig


def tab_reports():
    step_header("01", "Offline Benchmark & Evaluation Artifacts")
    st.caption("Generated via `python src/evaluate.py --model all`")
    results = []
    for name, cfg in MODEL_CONFIGS.items():
        rep = parse_report(os.path.join(OUTPUTS_DIR, f"classification_report_{cfg['key']}.txt"))
        if rep is not None:
            results.append((name, cfg, rep))
    if not results:
        empty_state("📊", "No evaluation reports yet",
                    "Run <code>python src/evaluate.py --model all</code> after training.")
        return

    scored = [(n, float(r["acc"]), float(r["f1"])) for n, _, r in results if r["acc"] and r["f1"]]
    if scored:
        best = max(scored, key=lambda s: s[1])
        kpi_row([
            ("Best accuracy", f"{best[1]:.1f}%", GREEN, best[0]),
            ("Best F1 (fake)", f"{max(s[2] for s in scored):.1f}%", INDIGO, max(scored, key=lambda s: s[2])[0]),
            ("Models evaluated", str(len(results)), CYAN, "with saved reports"),
        ])
        show_plot(benchmark_figure([s[0] for s in scored], [s[1] for s in scored], [s[2] for s in scored]),
                  key="rep_bench")

    st.markdown("#### Per-model detail")
    for name, cfg, rep in results:
        sup = rep["support"]
        tiny = bool(sup) and min(sup.values()) < MIN_TEST_IMAGES_PER_CLASS
        with st.container(border=True):
            c0, c1, c2 = st.columns([1.2, 2.2, 1.2], gap="medium")
            with c0:
                st.markdown(f"#### {cfg['icon']} {name}")
                st.caption(cfg["tag"])
            with c1:
                m1, m2 = st.columns(2)
                m1.metric("Test Accuracy", f"{rep['acc']}%" if rep["acc"] else "-")
                m2.metric("F1 (Fake class)", f"{rep['f1']}%" if rep["f1"] else "-")
                if sup:
                    st.caption("Support: " + " / ".join(f"{sup.get(c, 0)} {c}" for c in ("Real", "Fake")))
            with c2:
                if sup:
                    show_plot(support_figure(name, sup), key=f"rep_sup_{cfg['key']}")
            if tiny:
                st.warning(f"Small evaluation sample ({sup.get('Real', 0)} real / {sup.get('Fake', 0)} fake). "
                           "Re-run `evaluate.py` on the full 20k test split for reliable benchmarks.")

    st.divider()
    with st.expander("🖼️ ROC curves, confusion matrices & saved benchmark figure", expanded=False):
        p = os.path.join(OUTPUTS_DIR, "models_comparison_barchart.png")
        if os.path.exists(p):
            st.image(p, caption="Cross-Architecture Accuracy & F1 Benchmark", **FULL)
        cols = st.columns(len(MODEL_CONFIGS))
        for col, (name, cfg) in zip(cols, MODEL_CONFIGS.items()):
            for kind in ("roc_curve", "confusion_matrix"):
                img_p = os.path.join(OUTPUTS_DIR, f"{kind}_{cfg['key']}.png")
                if os.path.exists(img_p):
                    col.image(img_p, caption=f"{kind.replace('_', ' ').title()} · {name}", **FULL)


def tab_about():
    step_header("01", "System Architecture & Pipeline")
    steps = [
        ("01", "ROI EXTRACTION", "Face Detection",
         "YuNet DNN (with Haar fallback) isolates the primary face with an adjustable context margin (default 20%) and normalizes to 224×224."),
        ("02", "INFERENCE", "CNN Classification",
         "ImageNet-normalized tensors pass through ResNet-50, EfficientNet-B0, or Xception to compute P(Fake)."),
        ("03", "ATTRIBUTION", "Grad-CAM Heatmaps",
         "Gradients from the final convolutional block highlight spatial regions driving the classification."),
        ("04", "TEMPORAL", "Video Aggregation",
         "Samples video frames at fixed intervals and fuses face scores via mean probability or majority vote."),
    ]
    html = '<div class="flow">' + "".join(
        f'<div class="flow-step"><div class="flow-num">{n}</div><div class="arch-tag">{tag}</div>'
        f'<div class="arch-name">{title}</div><div class="arch-desc">{desc}</div></div>'
        for n, tag, title, desc in steps) + "</div>"
    st.markdown(html, unsafe_allow_html=True)

    st.divider()
    step_header("02", "Model Zoo")
    html = '<div class="zoo">' + "".join(
        f'<div class="zoo-card" style="--a:{cfg["accent"]}"><div class="zoo-icon">{cfg["icon"]}</div>'
        f'<div class="arch-tag" style="color:{cfg["accent"]}">{cfg["tag"]}</div>'
        f'<div class="arch-name">{name}</div><div class="arch-desc">{cfg["desc"]}</div></div>'
        for name, cfg in MODEL_CONFIGS.items()) + "</div>"
    st.markdown(html, unsafe_allow_html=True)

    st.divider()
    step_header("03", "Technology Stack")
    st.markdown('<div class="chips">' + "".join(f'<span class="chip">{c}</span>' for c in
                ["PyTorch", "OpenCV · YuNet", "Grad-CAM", "Streamlit", "Plotly", "NumPy · Pandas"]) + "</div>",
                unsafe_allow_html=True)


# --------------------------------------------------------------------------- main
def main():
    st.set_page_config(page_title="Deepfake Shield · Forensics", page_icon="🛡️", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    model_name, threshold, show_cam = sidebar()

    det = load_detector()
    det_name = "YuNet DNN" if det.yunet is not None else ("Haar Cascade" if det.cascade is not None else "None")
    n_ready = len(available_models())

    st.markdown(
        f'<div class="hero"><div class="hero-top">'
        f'<div class="hero-l">{LOGO_SVG % (64, 64)}<div>'
        f'<div class="live"><i></i>SYSTEM ONLINE</div>'
        f'<h1>Deepfake Shield</h1>'
        f'<p>Multi-architecture facial manipulation forensics &amp; Grad-CAM visual attribution.</p></div></div>'
        f'<div class="telemetry-bar">'
        f'<div class="telem"><span>ACTIVE MODEL</span><b class="c">{model_name}</b></div>'
        f'<div class="telem"><span>DEVICE</span><b>{str(DEVICE).upper()}</b></div>'
        f'<div class="telem"><span>DETECTOR</span><b>{det_name}</b></div>'
        f'<div class="telem"><span>CHECKPOINTS</span><b>{n_ready} / {len(MODEL_CONFIGS)}</b></div>'
        f'</div></div></div>',
        unsafe_allow_html=True,
    )

    t_img, t_cmp, t_vid, t_rep, t_abt = st.tabs([
        "📸 Image Screening",
        "⚖️ Multi-Model Compare",
        "🎬 Video Forensics",
        "📊 Evaluation Reports",
        "ℹ️ System Architecture",
    ])
    with t_img:
        tab_image(model_name, threshold, show_cam)
    with t_cmp:
        tab_compare(threshold)
    with t_vid:
        tab_video(model_name, threshold)
    with t_rep:
        tab_reports()
    with t_abt:
        tab_about()

    st.markdown('<div class="foot">DEEPFAKE SHIELD · PROBABILISTIC SCREENING AID — NOT LEGAL EVIDENCE</div>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()