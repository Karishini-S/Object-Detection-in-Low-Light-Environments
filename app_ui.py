
import streamlit as st
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from skimage.feature import hog
from PIL import Image
import time
import os

st.set_page_config(
    page_title="NightVision — Low-Light Detection",
    page_icon="🔦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════
# CSS — Rustic / Dark-room aesthetic
# ══════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@300;400;500;600&display=swap');

/* ── Reset gaps ── */
.main .block-container { padding-top:0.6rem !important; padding-bottom:1rem !important; }
[data-testid="stHeader"]  { display:none !important; }
[data-testid="stToolbar"] { display:none !important; }
section[data-testid="stSidebarContent"] { padding-top:1rem !important; }

/* ── Base ── */
html, body, [class*="css"], [data-testid] {
    font-family: 'Inter', sans-serif !important;
    background-color: #111210;
    color: #c8c4b0;
}
[data-testid="stAppViewContainer"] { background: #111210; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0d0d0b !important;
    border-right: 1px solid #2a2820;
}
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] small,
[data-testid="stSidebar"] span { color: #a09880 !important; }
[data-testid="stSidebar"] .stTextInput input {
    background: #1a1a16 !important;
    border: 1px solid #3a3828 !important;
    color: #c8c4b0 !important;
    border-radius: 4px !important;
    font-size: 0.82rem !important;
}
[data-testid="stSidebar"] .stTextInput input:focus {
    border-color: #c8a84b !important;
    box-shadow: none !important;
}

/* ── Selectbox ── */
[data-testid="stSelectbox"] * { cursor:pointer !important; caret-color:transparent !important; }
[data-testid="stSelectbox"] input { pointer-events:none !important; }
[data-baseweb="select"] > div {
    background: #1a1a16 !important;
    border-color: #3a3828 !important;
    box-shadow: none !important;
}
[data-baseweb="select"] > div:hover { border-color: #c8a84b !important; }
[data-baseweb="popover"] {
    background: #1a1a16 !important;
    border: 1px solid #3a3828 !important;
}

/* ── Slider ── */
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background: #c8a84b !important;
    border: 2px solid #c8a84b !important;
}
[data-testid="stSlider"] div[data-testid="stTickBarMin"],
[data-testid="stSlider"] div[data-testid="stTickBarMax"] { color:#5a5848 !important; }

/* ── Tabs — styled like film strips ── */
[data-testid="stTabs"] [role="tablist"] {
    border-bottom: 1px solid #2a2820 !important;
    gap: 0 !important;
}
[data-testid="stTabs"] button {
    font-family: 'Inter', sans-serif !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    color: #5a5848 !important;
    padding: 0.6rem 1.4rem !important;
    border-radius: 0 !important;
    border-bottom: 2px solid transparent !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #c8a84b !important;
    border-bottom: 2px solid #c8a84b !important;
    background: transparent !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] > div {
    background: #161614 !important;
    border: 1px dashed #3a3828 !important;
    border-radius: 6px !important;
}
[data-testid="stFileUploader"] button {
    background: #1e1e1a !important;
    border: 1px solid #3a3828 !important;
    color: #a09880 !important;
    border-radius: 4px !important;
}

/* ── Buttons ── */
[data-testid="stButton"] button {
    background: #1e1e1a !important;
    border: 1px solid #c8a84b !important;
    color: #c8a84b !important;
    border-radius: 3px !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.06em !important;
    font-weight: 500 !important;
}
[data-testid="stButton"] button:hover {
    background: rgba(200,168,75,0.12) !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] thead th {
    background: #1a1a16 !important;
    color: #8a8070 !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
}
[data-testid="stDataFrame"] { border: 1px solid #2a2820 !important; border-radius: 4px; }

/* ── Expander ── */
[data-testid="stExpander"] {
    border: 1px solid #2a2820 !important;
    border-radius: 4px !important;
    background: #141412 !important;
}

/* ── Custom classes ── */
.page-title {
    font-family: 'Bebas Neue', sans-serif !important;
    font-size: 2.6rem;
    letter-spacing: 0.12em;
    color: #c8a84b;
    line-height: 1;
    margin: 0;
}
.page-sub {
    font-size: 0.78rem;
    color: #5a5848;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-top: 0.2rem;
}
.header-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid #2a2820;
    padding-bottom: 0.8rem;
    margin-bottom: 1rem;
}
.header-left { display:flex; align-items:center; gap:1rem; }
.header-tags { display:flex; gap:0.5rem; align-items:center; }
.tag {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 3px 8px;
    border-radius: 2px;
}
.tag-gold  { background:#2a2410; color:#c8a84b; border:1px solid #3a3418; }
.tag-green { background:#102010; color:#6ab060; border:1px solid #204020; }
.tag-dim   { background:#1a1a16; color:#6a6858; border:1px solid #2a2820; }

.stat-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.6rem;
    margin: 0.8rem 0;
}
.stat-box {
    background: #161614;
    border: 1px solid #2a2820;
    border-radius: 4px;
    padding: 0.7rem 1rem;
}
.stat-box.highlight { border-color: #3a3418; background: #1a1810; }
.stat-num  { font-family:'Bebas Neue',sans-serif; font-size:1.8rem; color:#c8a84b; line-height:1; }
.stat-lbl  { font-size:0.65rem; color:#5a5848; text-transform:uppercase; letter-spacing:0.08em; margin-top:2px; }

.img-label {
    font-size: 0.68rem;
    color: #5a5848;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.3rem;
    padding-left: 2px;
    border-left: 2px solid #3a3418;
    padding-left: 6px;
}
.det-header {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.1rem;
    letter-spacing: 0.1em;
    color: #8a8070;
    margin: 0.8rem 0 0.4rem;
}
.sidebar-label {
    font-size: 0.68rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
    color: #5a5848 !important;
    margin-bottom: 0.2rem !important;
}
.status-ok   { background:#0e1a0e; border:1px solid #2a4a2a; color:#6ab060;
               border-radius:3px; padding:0.5rem 0.8rem; font-size:0.78rem; margin:0.3rem 0; }
.status-warn { background:#1a1810; border:1px solid #4a4020; color:#c8a84b;
               border-radius:3px; padding:0.5rem 0.8rem; font-size:0.78rem; margin:0.3rem 0; }
.status-err  { background:#1a0e0e; border:1px solid #4a2020; color:#c07070;
               border-radius:3px; padding:0.5rem 0.8rem; font-size:0.78rem; margin:0.3rem 0; }
.cam-hint {
    font-size:0.8rem; color:#5a5848; margin: 0.8rem 0 0.5rem;
    border-left: 2px solid #2a2820; padding-left: 0.7rem;
}
.phase-num {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 2.5rem;
    color: #2a2820;
    line-height: 1;
    float: left;
    margin-right: 0.5rem;
}
.phase-block {
    padding: 0.9rem 1rem;
    border: 1px solid #2a2820;
    border-radius: 4px;
    background: #141412;
    margin-bottom: 0.6rem;
}
.phase-title { font-size:0.75rem; font-weight:600; text-transform:uppercase;
               letter-spacing:0.1em; color:#8a8070; margin-bottom:0.3rem; }
.phase-body  { font-size:0.82rem; color:#8a8878; line-height:1.6; }
.class-chip {
    display:inline-block; font-size:0.68rem; padding:2px 7px;
    background:#161614; border:1px solid #2a2820; border-radius:2px;
    color:#7a7868; margin:2px; letter-spacing:0.04em;
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════
CLASSES = ["Bicycle","Boat","Bottle","Bus","Car","Cat",
           "Chair","Cup","Dog","Motorbike","People","Table"]

CLASS_COLORS = [
    (220,100, 80),(100,200,240),( 80,220,120),(240,180, 80),
    (200, 80,220),(220,220, 80),( 80,220,220),(220,120,200),
    (120,220, 80),( 80,120,220),(220,160, 80),(160,220,160),
]

# ══════════════════════════════════════════════
# Processing helpers
# ══════════════════════════════════════════════
def clahe_enhancement(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8)).apply(l)
    return cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_LAB2BGR)

def gamma_correction(img, gamma=None):
    if gamma is None:
        m = np.mean(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        gamma = 4.0 if m < 30 else (2.5 if m < 80 else 1.5)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    l_out = (np.power(l.astype(np.float32)/255.0, 1.0/gamma)*255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((l_out,a,b)), cv2.COLOR_LAB2BGR)

def apply_enhancement(img, mode):
    if mode == "CLAHE":            return clahe_enhancement(img)
    if mode == "Gamma Correction": return gamma_correction(img)
    if mode == "CLAHE + Gamma":    return gamma_correction(clahe_enhancement(img))
    return img.copy()

def detect_low_light(img, thr=80):
    m = float(np.mean(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))
    return m < thr, m

@st.cache_resource(show_spinner=False)
def load_cnn_backbone():
    cnn = models.resnet18(pretrained=False)
    cnn = nn.Sequential(*list(cnn.children())[:-1])
    cnn.eval()
    return cnn

_tfm = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

def hog_feats(img):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),(224,224))
    return hog(g, orientations=9, pixels_per_cell=(8,8),
               cells_per_block=(2,2), block_norm='L2-Hys')

def cnn_feats(img, cnn):
    t = _tfm(Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))).unsqueeze(0)
    with torch.no_grad(): return cnn(t).squeeze().numpy()

def load_yolo(path):
    from ultralytics import YOLO
    return YOLO(path)

def run_yolo(model, img, conf_thr):
    res = model(img, conf=conf_thr, verbose=False)[0]
    out = img.copy()
    dets = []
    h, w = out.shape[:2]
    scale = min(w,h)/700
    fs    = max(0.32, 0.42*scale)
    bt    = max(1, int(1.8*scale))
    lt    = max(1, int(2.2*scale))

    for box in res.boxes:
        x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
        cid   = int(box.cls[0])
        conf  = float(box.conf[0])
        name  = CLASSES[cid] if cid < len(CLASSES) else model.names.get(cid,str(cid))
        color = CLASS_COLORS[cid % len(CLASS_COLORS)]

        cv2.rectangle(out,(x1,y1),(x2,y2),color,lt)
        tag = f"{name} {conf:.0%}"
        (tw,th),_ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, fs, bt)
        pad = 3
        if y1-th-pad*2 >= 0:
            by1,by2,ty = y1-th-pad*2, y1, y1-pad
        else:
            by1,by2,ty = y2, y2+th+pad*2, y2+th+pad
        cv2.rectangle(out,(x1,by1),(x1+tw+pad*2,by2),color,-1)
        cv2.putText(out,tag,(x1+pad,ty),cv2.FONT_HERSHEY_SIMPLEX,fs,(0,0,0),bt)
        dets.append({"Class":name,"Confidence":f"{conf:.1%}","Box":f"{x1},{y1}→{x2},{y2}"})
    return out, dets

def run_pipeline(img, enh_mode, conf_thr, cnn, yolo):
    t0 = time.time()
    ll, bright = detect_low_light(img)
    enhanced   = apply_enhancement(img, enh_mode)
    hf = hog_feats(enhanced)
    cf = cnn_feats(enhanced, cnn)
    dets, ann = [], enhanced.copy()
    if yolo: ann, dets = run_yolo(yolo, enhanced, conf_thr)
    return dict(orig=img, enhanced=enhanced, ann=ann,
                ll=ll, bright=bright, dets=dets,
                hog_d=len(hf), cnn_d=len(cf),
                hyb_d=len(hf)+len(cf), ms=(time.time()-t0)*1000)

def rgb(img): return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# ══════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════
with st.sidebar:
    st.markdown("<div class='sidebar-label'>Model</div>", unsafe_allow_html=True)
    st.markdown("**YOLOv8 · best.pt**")

    default_path = os.path.join(r"D:\Sem_VI\RV\project\runs\detect\yolo_exdark_combined\weights\best.pt")
    model_path = st.text_input("Path to best.pt", value=default_path, label_visibility="collapsed")

    yolo_model = None
    if model_path:
        if "yolo_model" not in st.session_state or \
                st.session_state.get("yolo_model_path") != model_path:
            if os.path.isfile(model_path):
                try:
                    with st.spinner("Loading…"):
                        st.session_state["yolo_model"] = load_yolo(model_path)
                        st.session_state["yolo_model_path"] = model_path
                except Exception as e:
                    st.markdown(f'<div class="status-err">✕ {e}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="status-err">✕ File not found</div>', unsafe_allow_html=True)

        yolo_model = st.session_state.get("yolo_model")
        if yolo_model:
            st.markdown('<div class="status-ok">✓ Model loaded</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-warn">⚠ Enter path to best.pt</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-label'>Enhancement</div>", unsafe_allow_html=True)
    enh_mode = st.selectbox("Enhancement", ["None","CLAHE","Gamma Correction","CLAHE + Gamma"],
                            label_visibility="collapsed")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-label'>Confidence threshold</div>", unsafe_allow_html=True)
    conf_thr = st.slider("Confidence", 0.10, 1.0, 0.25, 0.05, label_visibility="collapsed")

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("""
<span class='tag tag-green'>HOG + CNN</span>
<span class='tag tag-gold'>YOLOv8</span>
<span class='tag tag-dim'>ExDark · 12cls</span>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
# Load CNN
# ══════════════════════════════════════════════
cnn_backbone = load_cnn_backbone()

# ══════════════════════════════════════════════
# Header
# ══════════════════════════════════════════════
st.markdown("""
<div class="header-bar">
  <div class="header-left">
    <div>
      <div class="page-title">NightVision</div>
      <div class="page-sub">Illumination-Invariant Object Detection · ExDark Dataset</div>
    </div>
  </div>
  <div class="header-tags">
    <span class="tag tag-green">HOG + ResNet-18</span>
    <span class="tag tag-gold">YOLOv8-nano</span>
    <span class="tag tag-dim">12 Classes</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
# Tabs
# ══════════════════════════════════════════════
tab_up, tab_cam, tab_info = st.tabs(["Upload Image", "Live Camera", "How It Works"])

# ────────────────────────────────────────────
# TAB 1 — UPLOAD
# ────────────────────────────────────────────
with tab_up:
    uploaded = st.file_uploader("", type=["jpg","jpeg","png","bmp","webp"],
                                label_visibility="collapsed")
    if uploaded:
        img_bgr = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None:
            st.error("Could not decode image.")
        else:
            with st.spinner("Processing…"):
                o = run_pipeline(img_bgr, enh_mode, conf_thr, cnn_backbone, yolo_model)

            # ── Stats row ──
            ll_label = "Low-Light" if o["ll"] else "Normal"
            ll_icon  = "◑" if o["ll"] else "○"
            st.markdown(f"""
<div class="stat-row">
  <div class="stat-box highlight">
    <div class="stat-num">{ll_icon}</div>
    <div class="stat-lbl">{ll_label}</div>
  </div>
  <div class="stat-box">
    <div class="stat-num">{o['bright']:.0f}</div>
    <div class="stat-lbl">Avg Brightness</div>
  </div>
  <div class="stat-box highlight">
    <div class="stat-num">{len(o['dets'])}</div>
    <div class="stat-lbl">Objects Found</div>
  </div>
  <div class="stat-box">
    <div class="stat-num">{o['ms']:.0f}<span style="font-size:1rem;color:#5a5848">ms</span></div>
    <div class="stat-lbl">Inference Time</div>
  </div>
</div>
""", unsafe_allow_html=True)

            # ── Images — big detection on right, two small on left ──
            col_left, col_right = st.columns([1, 1], gap="medium")

            with col_left:
                st.markdown('<div class="img-label">Original</div>', unsafe_allow_html=True)
                st.image(rgb(o["orig"]), use_container_width=True)
                st.markdown(f'<div class="img-label" style="margin-top:0.6rem">{enh_mode if enh_mode != "None" else "No"} Enhancement</div>', unsafe_allow_html=True)
                st.image(rgb(o["enhanced"]), use_container_width=True)

            with col_right:
                st.markdown('<div class="img-label">Detection Result</div>', unsafe_allow_html=True)
                st.image(rgb(o["ann"]), use_container_width=True)

            # ── Detection list ──
            if not yolo_model:
                st.markdown('<div class="status-warn" style="margin-top:0.8rem">⚠ Load best.pt in the sidebar to enable detection</div>', unsafe_allow_html=True)
            elif not o["dets"]:
                st.markdown('<div class="status-warn" style="margin-top:0.8rem">No detections above threshold — try lowering confidence</div>', unsafe_allow_html=True)
            else:
                import pandas as pd
                st.markdown(f'<div class="det-header">Detections — {len(o["dets"])} object{"s" if len(o["dets"])!=1 else ""}</div>',
                            unsafe_allow_html=True)
                st.dataframe(pd.DataFrame(o["dets"]), use_container_width=True, hide_index=True)

            # ── Feature expander ──
            with st.expander("Hybrid Feature Vector — Phase 5"):
                f1,f2,f3 = st.columns(3)
                f1.metric("HOG", f"{o['hog_d']:,}")
                f2.metric("CNN (ResNet-18)", f"{o['cnn_d']:,}")
                f3.metric("Fused", f"{o['hyb_d']:,}")
                st.caption("HOG → local gradient structure.  CNN → deep semantic embedding.  Fused → illumination-invariant descriptor fed to MLP classifier.")

# ────────────────────────────────────────────
# TAB 2 — LIVE CAMERA
# ────────────────────────────────────────────
with tab_cam:
    if "cam_on" not in st.session_state:
        st.session_state["cam_on"] = False

    c1, _ = st.columns([1, 5])
    with c1:
        btn_label = "⏹  Stop" if st.session_state["cam_on"] else "⬤  Start Camera"
        if st.button(btn_label, use_container_width=True):
            st.session_state["cam_on"] = not st.session_state["cam_on"]
            st.rerun()

    cam_img = None
    if st.session_state["cam_on"]:
        st.markdown('<div class="cam-hint">Point camera at a low-light scene and click Take Photo</div>',
                    unsafe_allow_html=True)
        cam_img = st.camera_input("", label_visibility="collapsed")

    if cam_img:
        img_bgr = cv2.imdecode(np.frombuffer(cam_img.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is not None:
            with st.spinner("Processing…"):
                o = run_pipeline(img_bgr, enh_mode, conf_thr, cnn_backbone, yolo_model)

            col_l, col_r = st.columns([1,1], gap="medium")
            with col_l:
                st.markdown('<div class="img-label">Captured</div>', unsafe_allow_html=True)
                st.image(rgb(o["orig"]), use_container_width=True)
                st.markdown(f'<div class="img-label" style="margin-top:0.6rem">{enh_mode if enh_mode != "None" else "No"} Enhancement</div>', unsafe_allow_html=True)
                st.image(rgb(o["enhanced"]), use_container_width=True)
            with col_r:
                st.markdown('<div class="img-label">Detection Result</div>', unsafe_allow_html=True)
                st.image(rgb(o["ann"]), use_container_width=True)

            st.markdown(f"""
<div class="stat-row" style="margin-top:0.8rem">
  <div class="stat-box"><div class="stat-num">{o['bright']:.0f}</div><div class="stat-lbl">Brightness</div></div>
  <div class="stat-box highlight"><div class="stat-num">{'◑' if o['ll'] else '○'}</div><div class="stat-lbl">{'Low-Light' if o['ll'] else 'Normal'}</div></div>
  <div class="stat-box highlight"><div class="stat-num">{len(o['dets'])}</div><div class="stat-lbl">Objects</div></div>
  <div class="stat-box"><div class="stat-num">{o['ms']:.0f}<span style="font-size:1rem;color:#5a5848">ms</span></div><div class="stat-lbl">Inference</div></div>
</div>
""", unsafe_allow_html=True)

            if yolo_model and o["dets"]:
                import pandas as pd
                st.markdown(f'<div class="det-header">Detections — {len(o["dets"])}</div>', unsafe_allow_html=True)
                st.dataframe(pd.DataFrame(o["dets"]), use_container_width=True, hide_index=True)

# ────────────────────────────────────────────
# TAB 3 — HOW IT WORKS
# ────────────────────────────────────────────
with tab_info:
    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        for num, title, body in [
            ("01", "Preprocessing",
             "Parse ExDark annotations → convert to YOLO format → visualise bounding boxes on raw images."),
            ("02", "Illumination Enhancement",
             "CLAHE applies adaptive histogram equalisation in LAB colour space. Gamma correction boosts the L-channel with an adaptive power-law transform (γ = 1.5–4.0 based on scene brightness)."),
            ("03", "Dataset Split",
             "Train / Val / Test partitioned using the official ExDark imageclasslist.txt to ensure no data leakage."),
        ]:
            st.markdown(f"""
<div class="phase-block">
  <span class="phase-num">{num}</span>
  <div class="phase-title">{title}</div>
  <div class="phase-body">{body}</div>
</div>""", unsafe_allow_html=True)

    with col_b:
        for num, title, body in [
            ("04", "YOLOv8 Baseline Detection",
             "YOLOv8-nano trained for 50 epochs on raw ExDark images. <b>best.pt</b> is the checkpoint with the highest validation mAP — loaded directly here."),
            ("05", "Hybrid Feature Fusion",
             "<b>HOG</b> — 9 orientations, 8×8 cells, L2-Hys normalisation → captures local edge structure.<br><b>CNN (ResNet-18)</b> — global avg-pool → 512-d semantic vector.<br><b>Fusion</b> — concatenate → StandardScaler → MLP classifier. Optional PCA (128/256 components)."),
        ]:
            st.markdown(f"""
<div class="phase-block">
  <span class="phase-num">{num}</span>
  <div class="phase-title">{title}</div>
  <div class="phase-body">{body}</div>
</div>""", unsafe_allow_html=True)

        st.markdown("<div class='phase-title' style='margin-top:0.8rem;margin-bottom:0.4rem'>ExDark Classes</div>", unsafe_allow_html=True)
        st.markdown(" ".join([f"<span class='class-chip'>{c}</span>" for c in CLASSES]),
                    unsafe_allow_html=True)

