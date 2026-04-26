# ================================================
#   DEEPSHIELD v2.0 - app.py
#   Advanced Deepfake Detection System
#
#   UNIQUE FEATURES:
#   ✅ GradCAM Heatmap
#   ✅ Batch Image Detection
#   ✅ Confidence Gauge Meter
#   ✅ Detection History Log
#   ✅ PDF Report Export
#   ✅ Forensic Analysis Panel
#   ✅ Statistics Dashboard
#   ✅ Video Detection
#
#   INSTALL EXTRA LIBRARIES:
#   pip install reportlab matplotlib
#
#   HOW TO RUN:
#   streamlit run app.py
# ================================================

import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import timm
import cv2
import numpy as np
from PIL import Image
import os
import tempfile
import time
import json
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import io
import base64

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="DeepShield v2.0",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&family=Rajdhani:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    background-color: #080c14;
    color: #c8d8e8;
    font-family: 'Rajdhani', sans-serif;
}
#MainMenu, footer, header { visibility: hidden; }
.main .block-container { padding: 2rem 3rem; max-width: 1300px; }

.hero-title {
    font-family: 'Orbitron', monospace;
    font-size: 3rem; font-weight: 900;
    background: linear-gradient(135deg, #00f5ff, #0080ff, #7b2fff);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    text-align: center; letter-spacing: 4px; margin-bottom: 0.2rem;
}
.hero-subtitle {
    font-family: 'Share Tech Mono', monospace; font-size: 0.9rem;
    color: #4a9eff; text-align: center; letter-spacing: 3px; margin-bottom: 0.5rem;
}
.hero-version {
    font-family: 'Share Tech Mono', monospace; font-size: 0.75rem;
    color: #1a4a7a; text-align: center; letter-spacing: 2px; margin-bottom: 2rem;
}
.glow-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #00f5ff, #0080ff, transparent);
    margin: 1.2rem 0; border: none;
}
.card {
    background: linear-gradient(145deg, #0d1626, #111d2e);
    border: 1px solid #1a3a5c; border-radius: 12px;
    padding: 1.5rem; margin-bottom: 1rem;
}
.result-fake {
    background: linear-gradient(145deg, #1a0a0a, #2a0f0f);
    border: 2px solid #ff3333; border-radius: 12px;
    padding: 1.5rem 2rem; text-align: center;
    animation: pulse-red 2s infinite;
}
.result-real {
    background: linear-gradient(145deg, #091a0d, #0f2a14);
    border: 2px solid #00ff88; border-radius: 12px;
    padding: 1.5rem 2rem; text-align: center;
    animation: pulse-green 2s infinite;
}
@keyframes pulse-red {
    0%,100%{box-shadow:0 0 20px rgba(255,50,50,0.2);}
    50%{box-shadow:0 0 40px rgba(255,50,50,0.45);}
}
@keyframes pulse-green {
    0%,100%{box-shadow:0 0 20px rgba(0,255,136,0.2);}
    50%{box-shadow:0 0 40px rgba(0,255,136,0.45);}
}
.result-label-fake { font-family:'Orbitron',monospace; font-size:2rem; font-weight:900; color:#ff4444; letter-spacing:3px; }
.result-label-real { font-family:'Orbitron',monospace; font-size:2rem; font-weight:900; color:#00ff88; letter-spacing:3px; }
.result-confidence { font-family:'Share Tech Mono',monospace; font-size:1rem; color:#8ab4d4; margin-top:0.5rem; }
.stat-box {
    background:#0d1626; border:1px solid #1a3a5c;
    border-radius:8px; padding:1rem; text-align:center;
}
.stat-value { font-family:'Orbitron',monospace; font-size:1.5rem; font-weight:700; color:#00f5ff; }
.stat-label { font-family:'Share Tech Mono',monospace; font-size:0.7rem; color:#4a7a9b; letter-spacing:2px; margin-top:0.2rem; }
.section-header {
    font-family:'Orbitron',monospace; font-size:0.85rem;
    color:#4a9eff; letter-spacing:3px; margin-bottom:0.8rem; text-transform:uppercase;
}
.stTabs [data-baseweb="tab-list"] { background:#0d1626; border-radius:10px; padding:4px; gap:4px; }
.stTabs [data-baseweb="tab"] { font-family:'Orbitron',monospace; font-size:0.72rem; color:#4a7a9b; letter-spacing:2px; border-radius:8px; padding:0.5rem 1.2rem; }
.stTabs [aria-selected="true"] { background:linear-gradient(135deg,#0a2a4a,#0a1a3a)!important; color:#00f5ff!important; border:1px solid #1a4a7a!important; }
.stButton>button {
    font-family:'Orbitron',monospace; font-size:0.8rem; letter-spacing:2px;
    background:linear-gradient(135deg,#0a2a4a,#0a1a3a); color:#00f5ff;
    border:1px solid #1a4a7a; border-radius:8px; padding:0.5rem 1.5rem; transition:all 0.3s;
}
.stButton>button:hover { border-color:#00f5ff; box-shadow:0 0 15px rgba(0,245,255,0.3); }
[data-testid="stSidebar"] { background:#080c14; border-right:1px solid #1a3a5c; }
.stProgress>div>div { background:linear-gradient(90deg,#0080ff,#00f5ff)!important; border-radius:4px; }
[data-testid="metric-container"] { background:#0d1626; border:1px solid #1a3a5c; border-radius:8px; padding:0.8rem; }

.history-item {
    background:#0d1626; border:1px solid #1a3a5c; border-radius:8px;
    padding:0.8rem 1rem; margin-bottom:0.5rem;
    display:flex; justify-content:space-between; align-items:center;
}
.history-fake { border-left:3px solid #ff4444!important; }
.history-real { border-left:3px solid #00ff88!important; }
.badge-fake { display:inline-block; background:#2a0f0f; color:#ff4444; border:1px solid #ff3333; border-radius:4px; padding:2px 8px; font-family:'Share Tech Mono',monospace; font-size:0.75rem; }
.badge-real { display:inline-block; background:#091a0d; color:#00ff88; border:1px solid #00ff88; border-radius:4px; padding:2px 8px; font-family:'Share Tech Mono',monospace; font-size:0.75rem; }
.forensic-box {
    background:#060e1a; border:1px solid #1a3a5c; border-radius:8px;
    padding:1rem; font-family:'Share Tech Mono',monospace; font-size:0.78rem; color:#4a9eff;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SESSION STATE — for history log
# ─────────────────────────────────────────────

if "history" not in st.session_state:
    st.session_state.history = []
if "total_scans" not in st.session_state:
    st.session_state.total_scans = 0
if "total_fake" not in st.session_state:
    st.session_state.total_fake = 0
if "total_real" not in st.session_state:
    st.session_state.total_real = 0


# ─────────────────────────────────────────────
# AI MODEL
# ─────────────────────────────────────────────

class DeepfakeDetector(nn.Module):
    def __init__(self):
        super(DeepfakeDetector, self).__init__()
        self.backbone = timm.create_model(
            "efficientnet_b4", pretrained=False,
            num_classes=0, global_pool="avg"
        )
        num_features = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(num_features, 256),
            nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


@st.cache_resource
def load_model(weights_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DeepfakeDetector()
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model, device


def get_model():
    model_path = "models/model.pth"
    if os.path.exists(model_path):
        try:
            return load_model(model_path)
        except:
            pass
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DeepfakeDetector()
    model.to(device)
    model.eval()
    return model, device


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def extract_face(pil_image):
    img_rgb  = np.array(pil_image.convert("RGB"))
    img_bgr  = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces    = cascade.detectMultiScale(img_gray, 1.1, 5, minSize=(30, 30))
    face_found = len(faces) > 0
    if face_found:
        x, y, w, h = faces[0]
        m = 20
        x1=max(0,x-m); y1=max(0,y-m)
        x2=min(img_rgb.shape[1],x+w+m); y2=min(img_rgb.shape[0],y+h+m)
        crop = img_rgb[y1:y2, x1:x2]
    else:
        crop = img_rgb
    face_pil = Image.fromarray(crop).resize((224, 224), Image.BILINEAR)
    return face_pil, face_found


def preprocess(pil_image):
    t = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    return t(pil_image).unsqueeze(0)


def predict(pil_image, model, device):
    face, face_found = extract_face(pil_image)
    tensor = preprocess(face).to(device)
    with torch.no_grad():
        fake_prob = model(tensor).item()
    return fake_prob, face_found, face


# ─────────────────────────────────────────────
# FEATURE 1: GRADCAM HEATMAP
# Shows WHICH part of face triggered the AI
# ─────────────────────────────────────────────

def generate_gradcam(pil_image, model, device):
    """
    GradCAM: Highlights which regions of the face
    the AI focused on when making its decision.
    Red = high attention, Blue = low attention
    """
    try:
        face, _ = extract_face(pil_image)
        tensor  = preprocess(face).to(device)
        tensor.requires_grad_()

        # Hook to capture gradients
        gradients = []
        activations = []

        def save_gradient(grad):
            gradients.append(grad)

        def forward_hook(module, input, output):
            activations.append(output)
            output.register_hook(save_gradient)

        # Attach hook to last conv layer
        target_layer = model.backbone.conv_head
        hook = target_layer.register_forward_hook(forward_hook)

        # Forward pass
        output = model(tensor)
        model.zero_grad()
        output.backward()
        hook.remove()

        if not gradients or not activations:
            return None

        # Compute GradCAM
        grads  = gradients[0].cpu().data.numpy()[0]
        acts   = activations[0].cpu().data.numpy()[0]
        weights = np.mean(grads, axis=(1, 2))
        cam    = np.zeros(acts.shape[1:], dtype=np.float32)

        for i, w in enumerate(weights):
            cam += w * acts[i]

        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (224, 224))
        if cam.max() != 0:
            cam = cam / cam.max()

        # Overlay heatmap on face image
        face_np   = np.array(face)
        heatmap   = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap   = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay   = (0.5 * face_np + 0.5 * heatmap).astype(np.uint8)

        return Image.fromarray(overlay)

    except Exception as e:
        return None


# ─────────────────────────────────────────────
# FEATURE 2: CONFIDENCE GAUGE
# ─────────────────────────────────────────────

def draw_gauge(fake_prob):
    """Draws a semicircular gauge meter showing fake probability."""
    fig, ax = plt.subplots(figsize=(4, 2.5), facecolor="#080c14")
    ax.set_facecolor("#080c14")

    # Draw gauge arc background
    theta = np.linspace(np.pi, 0, 200)
    r = 1.0

    # Background arc
    ax.plot(np.cos(theta), np.sin(theta), color="#1a3a5c", linewidth=18, solid_capstyle="round")

    # Colored fill based on probability
    fill_theta = np.linspace(np.pi, np.pi - fake_prob * np.pi, 200)
    color = "#ff4444" if fake_prob > 0.5 else "#00ff88"
    ax.plot(np.cos(fill_theta), np.sin(fill_theta), color=color, linewidth=18, solid_capstyle="round")

    # Needle
    angle = np.pi - fake_prob * np.pi
    ax.annotate("", xy=(0.75 * np.cos(angle), 0.75 * np.sin(angle)),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="white", lw=2))

    # Center dot
    ax.plot(0, 0, "o", color="white", markersize=8, zorder=5)

    # Labels
    ax.text(-1.1, -0.15, "REAL", color="#00ff88", fontsize=9, ha="center",
            fontfamily="monospace", fontweight="bold")
    ax.text(1.1, -0.15, "FAKE", color="#ff4444", fontsize=9, ha="center",
            fontfamily="monospace", fontweight="bold")
    ax.text(0, -0.35, f"{fake_prob*100:.1f}%", color=color,
            fontsize=18, ha="center", fontfamily="monospace", fontweight="bold")
    ax.text(0, -0.6, "FAKE PROBABILITY", color="#4a7a9b",
            fontsize=7, ha="center", fontfamily="monospace")

    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-0.8, 1.2)
    ax.axis("off")
    plt.tight_layout(pad=0.1)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight",
                facecolor="#080c14", transparent=False)
    plt.close()
    buf.seek(0)
    return Image.open(buf)


# ─────────────────────────────────────────────
# FEATURE 3: FORENSIC ANALYSIS
# Analyzes image artifacts, noise, compression
# ─────────────────────────────────────────────

def forensic_analysis(pil_image):
    """
    Performs basic forensic checks on the image:
    - Noise level analysis
    - Color channel statistics
    - Compression artifact detection
    - Edge sharpness score
    """
    img_np  = np.array(pil_image.convert("RGB"))
    gray    = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    # Noise level (Laplacian variance)
    noise_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Edge sharpness
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / edges.size * 100

    # Color channel stats
    r_mean = img_np[:,:,0].mean()
    g_mean = img_np[:,:,1].mean()
    b_mean = img_np[:,:,2].mean()
    color_variance = np.std([r_mean, g_mean, b_mean])

    # Compression artifacts (DCT-based)
    img_float = gray.astype(np.float32)
    dct = cv2.dct(img_float)
    compression_score = np.mean(np.abs(dct[8:, 8:])) * 100

    # Symmetry score (deepfakes often have asymmetry)
    h, w = gray.shape
    left  = gray[:, :w//2]
    right = cv2.flip(gray[:, w//2:], 1)
    min_w = min(left.shape[1], right.shape[1])
    symmetry = 100 - (np.mean(np.abs(left[:, :min_w].astype(float) - right[:, :min_w].astype(float))) / 255 * 100)

    return {
        "noise_score"       : round(noise_score, 1),
        "edge_density"      : round(edge_density, 2),
        "color_variance"    : round(color_variance, 2),
        "compression_score" : round(compression_score, 4),
        "symmetry_score"    : round(symmetry, 1),
        "r_mean": round(r_mean,1), "g_mean": round(g_mean,1), "b_mean": round(b_mean,1)
    }


# ─────────────────────────────────────────────
# FEATURE 4: PDF REPORT GENERATOR
# ─────────────────────────────────────────────

def generate_pdf_report(results_list):
    """Generates a professional PDF report of detection results."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.units import cm

        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4,
                                rightMargin=2*cm, leftMargin=2*cm,
                                topMargin=2*cm, bottomMargin=2*cm)

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle("title", parent=styles["Title"],
                                     fontSize=20, textColor=colors.HexColor("#0080ff"),
                                     spaceAfter=6)
        subtitle_style = ParagraphStyle("subtitle", parent=styles["Normal"],
                                        fontSize=10, textColor=colors.HexColor("#666666"),
                                        spaceAfter=20)
        heading_style = ParagraphStyle("heading", parent=styles["Heading2"],
                                       fontSize=13, textColor=colors.HexColor("#003399"),
                                       spaceAfter=8)
        body_style = ParagraphStyle("body", parent=styles["Normal"],
                                    fontSize=10, spaceAfter=6)

        story = []
        story.append(Paragraph("🛡 DeepShield Detection Report", title_style))
        story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Total Analyzed: {len(results_list)}", subtitle_style))
        story.append(Spacer(1, 0.3*cm))

        # Summary
        fake_count = sum(1 for r in results_list if r["label"] == "FAKE")
        real_count = len(results_list) - fake_count
        story.append(Paragraph("Executive Summary", heading_style))

        summary_data = [
            ["Metric", "Value"],
            ["Total Images Analyzed", str(len(results_list))],
            ["Deepfakes Detected",    str(fake_count)],
            ["Authentic Images",      str(real_count)],
            ["Detection Rate",        f"{fake_count/max(len(results_list),1)*100:.1f}%"],
        ]
        summary_table = Table(summary_data, colWidths=[9*cm, 6*cm])
        summary_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#0a2a4a")),
            ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
            ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
            ("FONTSIZE",   (0,0), (-1,-1), 10),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#f0f4ff"), colors.white]),
            ("GRID",       (0,0), (-1,-1), 0.5, colors.HexColor("#cccccc")),
            ("PADDING",    (0,0), (-1,-1), 8),
        ]))
        story.append(summary_table)
        story.append(Spacer(1, 0.5*cm))

        # Detailed results
        story.append(Paragraph("Detailed Results", heading_style))
        detail_data = [["#", "Filename", "Result", "Fake Prob", "Real Prob", "Confidence"]]
        for i, r in enumerate(results_list):
            detail_data.append([
                str(i+1),
                r.get("filename", f"Image {i+1}")[:25],
                r["label"],
                f"{r['fake_prob']*100:.1f}%",
                f"{r['real_prob']*100:.1f}%",
                f"{r['confidence']:.1f}%",
            ])
        detail_table = Table(detail_data, colWidths=[1*cm, 5.5*cm, 2.5*cm, 2.5*cm, 2.5*cm, 2.5*cm])
        detail_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#0a2a4a")),
            ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
            ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
            ("FONTSIZE",   (0,0), (-1,-1), 9),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#f0f4ff"), colors.white]),
            ("GRID",       (0,0), (-1,-1), 0.5, colors.HexColor("#cccccc")),
            ("PADDING",    (0,0), (-1,-1), 6),
        ]))
        story.append(detail_table)
        story.append(Spacer(1, 0.5*cm))
        story.append(Paragraph("Generated by DeepShield v2.0 — AI Deepfake Detection System", body_style))

        doc.build(story)
        buf.seek(0)
        return buf.getvalue()

    except ImportError:
        return None


# ─────────────────────────────────────────────
# RESULT HTML
# ─────────────────────────────────────────────

def result_html(label, confidence, fake_prob, real_prob):
    if label == "FAKE":
        return f"""<div class="result-fake">
            <div class="result-label-fake">🚨 DEEPFAKE DETECTED</div>
            <div class="result-confidence">Confidence: {confidence:.1f}% &nbsp;·&nbsp; Fake: {fake_prob*100:.1f}% &nbsp;·&nbsp; Real: {real_prob*100:.1f}%</div>
        </div>"""
    return f"""<div class="result-real">
        <div class="result-label-real">✅ AUTHENTIC IMAGE</div>
        <div class="result-confidence">Confidence: {confidence:.1f}% &nbsp;·&nbsp; Fake: {fake_prob*100:.1f}% &nbsp;·&nbsp; Real: {real_prob*100:.1f}%</div>
    </div>"""


def add_to_history(filename, label, fake_prob, confidence):
    st.session_state.history.insert(0, {
        "time"      : datetime.now().strftime("%H:%M:%S"),
        "filename"  : filename,
        "label"     : label,
        "fake_prob" : fake_prob,
        "confidence": confidence,
    })
    st.session_state.total_scans += 1
    if label == "FAKE":
        st.session_state.total_fake += 1
    else:
        st.session_state.total_real += 1
    if len(st.session_state.history) > 50:
        st.session_state.history = st.session_state.history[:50]


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown('<p class="section-header">⚙ System Status</p>', unsafe_allow_html=True)

    model_path    = "models/model.pth"
    model_exists  = os.path.exists(model_path)
    gpu_available = torch.cuda.is_available()

    status_color = "#00ff88" if model_exists else "#ff4444"
    status_text  = "READY" if model_exists else "NO MODEL"
    st.markdown(f'<div class="stat-box"><div class="stat-value" style="color:{status_color}">{status_text}</div><div class="stat-label">MODEL STATUS</div></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    hw = "GPU ⚡" if gpu_available else "CPU"
    hw_color = "#00ff88" if gpu_available else "#ffaa00"
    st.markdown(f'<div class="stat-box"><div class="stat-value" style="color:{hw_color}">{hw}</div><div class="stat-label">HARDWARE</div></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # Live session stats
    st.markdown('<p class="section-header">📊 Session Stats</p>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f'<div class="stat-box"><div class="stat-value">{st.session_state.total_scans}</div><div class="stat-label">SCANS</div></div>', unsafe_allow_html=True)
    with c2:
        rate = f"{st.session_state.total_fake/max(st.session_state.total_scans,1)*100:.0f}%"
        st.markdown(f'<div class="stat-box"><div class="stat-value" style="color:#ff4444">{rate}</div><div class="stat-label">FAKE RATE</div></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown('<p class="section-header">🎛 Settings</p>', unsafe_allow_html=True)
    threshold = st.slider("Detection Threshold", 0.1, 0.9, 0.5, 0.05)
    show_heatmap  = st.toggle("Show GradCAM Heatmap", value=True)
    show_forensic = st.toggle("Show Forensic Analysis", value=True)
    frames_to_sample = st.slider("Video Frames to Analyze", 5, 30, 10)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<p class="section-header">📖 How to Train</p>', unsafe_allow_html=True)
    st.markdown("""
<div style="background:linear-gradient(145deg,#0a1628,#0d1f35);
            border:1px solid #1a3a5c; border-radius:10px; padding:1rem 1.1rem;">
  <div style="display:flex;align-items:flex-start;margin-bottom:0.75rem;">
    <div style="background:#0a2a4a;color:#00f5ff;font-family:'Orbitron',monospace;
                font-size:0.7rem;font-weight:700;border-radius:50%;width:22px;height:22px;
                display:flex;align-items:center;justify-content:center;
                flex-shrink:0;margin-right:0.6rem;margin-top:2px;">1</div>
    <div><div style="font-family:'Rajdhani',sans-serif;color:#8ab4d4;font-size:0.82rem;font-weight:600;">Add images to:</div>
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.72rem;color:#4a9eff;margin-top:2px;">📁 dataset/real/<br>📁 dataset/fake/</div></div>
  </div>
  <div style="display:flex;align-items:flex-start;margin-bottom:0.75rem;">
    <div style="background:#0a2a4a;color:#00f5ff;font-family:'Orbitron',monospace;
                font-size:0.7rem;font-weight:700;border-radius:50%;width:22px;height:22px;
                display:flex;align-items:center;justify-content:center;
                flex-shrink:0;margin-right:0.6rem;margin-top:2px;">2</div>
    <div><div style="font-family:'Rajdhani',sans-serif;color:#8ab4d4;font-size:0.82rem;font-weight:600;">Run in terminal:</div>
    <div style="background:#060e1a;border:1px solid #1a3a5c;border-radius:5px;
                font-family:'Share Tech Mono',monospace;font-size:0.72rem;
                color:#00f5ff;padding:4px 8px;margin-top:4px;">$ python train.py</div></div>
  </div>
  <div style="display:flex;align-items:flex-start;">
    <div style="background:#0a2a4a;color:#00f5ff;font-family:'Orbitron',monospace;
                font-size:0.7rem;font-weight:700;border-radius:50%;width:22px;height:22px;
                display:flex;align-items:center;justify-content:center;
                flex-shrink:0;margin-right:0.6rem;margin-top:2px;">3</div>
    <div><div style="font-family:'Rajdhani',sans-serif;color:#8ab4d4;font-size:0.82rem;font-weight:600;">Reload this app</div>
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.72rem;color:#00ff88;margin-top:2px;">✅ Model ready!</div></div>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────

st.markdown('<div class="hero-title">🛡 DEEPSHIELD</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">[ AI-POWERED DEEPFAKE DETECTION SYSTEM ]</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-version">VERSION 2.0 &nbsp;·&nbsp; EFFICIENTNET-B4 &nbsp;·&nbsp; GRADCAM &nbsp;·&nbsp; FORENSIC ANALYSIS</div>', unsafe_allow_html=True)
st.markdown('<hr class="glow-divider">', unsafe_allow_html=True)


# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs([
    "🖼  IMAGE", "📦  BATCH", "🎬  VIDEO", "📋  HISTORY"
])


# ══════════════════════════════════════════════
# TAB 1 — SINGLE IMAGE DETECTION
# ══════════════════════════════════════════════

with tab1:
    st.markdown("<br>", unsafe_allow_html=True)
    uploaded_img = st.file_uploader("Upload a face image", type=["jpg","jpeg","png","webp"], key="single_img")

    if uploaded_img:
        image = Image.open(uploaded_img).convert("RGB")
        model, device = get_model()

        # Row 1: Original + Face + Heatmap
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<p class="section-header">📷 Original</p>', unsafe_allow_html=True)
            st.image(image, use_container_width=True)

        with c2:
            st.markdown('<p class="section-header">👤 Face Crop</p>', unsafe_allow_html=True)
            face_img, face_found = extract_face(image)
            st.image(face_img, use_container_width=True)
            if face_found:
                st.markdown('<span class="badge-real">✅ FACE DETECTED</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="badge-fake">⚠ NO FACE</span>', unsafe_allow_html=True)

        with c3:
            st.markdown('<p class="section-header">🔥 GradCAM Heatmap</p>', unsafe_allow_html=True)
            if show_heatmap:
                with st.spinner("Generating heatmap..."):
                    heatmap_img = generate_gradcam(image, model, device)
                if heatmap_img:
                    st.image(heatmap_img, use_container_width=True)
                    st.caption("🔴 Red = AI focused here for detection")
                else:
                    st.info("Heatmap unavailable")
            else:
                st.info("Enable heatmap in sidebar")

        st.markdown('<hr class="glow-divider">', unsafe_allow_html=True)

        # Run prediction
        with st.spinner("🤖 Analyzing..."):
            fake_prob, _, _ = predict(image, model, device)
            real_prob = 1 - fake_prob
            label     = "FAKE" if fake_prob >= threshold else "REAL"
            confidence = fake_prob * 100 if label == "FAKE" else real_prob * 100
            time.sleep(0.3)

        # Result + Gauge side by side
        r1, r2 = st.columns([2, 1])
        with r1:
            st.markdown('<p class="section-header">🎯 Verdict</p>', unsafe_allow_html=True)
            st.markdown(result_html(label, confidence, fake_prob, real_prob), unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            p1, p2 = st.columns(2)
            with p1:
                st.markdown(f'<div class="stat-box"><div class="stat-value" style="color:#ff4444">{fake_prob*100:.1f}%</div><div class="stat-label">FAKE PROBABILITY</div></div>', unsafe_allow_html=True)
                st.progress(float(fake_prob))
            with p2:
                st.markdown(f'<div class="stat-box"><div class="stat-value" style="color:#00ff88">{real_prob*100:.1f}%</div><div class="stat-label">REAL PROBABILITY</div></div>', unsafe_allow_html=True)
                st.progress(float(real_prob))

        with r2:
            st.markdown('<p class="section-header">🎯 Gauge Meter</p>', unsafe_allow_html=True)
            gauge = draw_gauge(fake_prob)
            st.image(gauge, use_container_width=True)

        # Forensic Analysis
        if show_forensic:
            st.markdown('<hr class="glow-divider">', unsafe_allow_html=True)
            st.markdown('<p class="section-header">🔬 Forensic Analysis</p>', unsafe_allow_html=True)
            with st.spinner("Running forensic checks..."):
                forensics = forensic_analysis(image)

            f1, f2, f3, f4, f5 = st.columns(5)
            with f1:
                st.markdown(f'<div class="stat-box"><div class="stat-value" style="font-size:1.1rem">{forensics["noise_score"]}</div><div class="stat-label">NOISE LEVEL</div></div>', unsafe_allow_html=True)
            with f2:
                st.markdown(f'<div class="stat-box"><div class="stat-value" style="font-size:1.1rem">{forensics["edge_density"]}%</div><div class="stat-label">EDGE DENSITY</div></div>', unsafe_allow_html=True)
            with f3:
                st.markdown(f'<div class="stat-box"><div class="stat-value" style="font-size:1.1rem">{forensics["symmetry_score"]}%</div><div class="stat-label">FACE SYMMETRY</div></div>', unsafe_allow_html=True)
            with f4:
                st.markdown(f'<div class="stat-box"><div class="stat-value" style="font-size:1.1rem">{forensics["color_variance"]}</div><div class="stat-label">COLOR VARIANCE</div></div>', unsafe_allow_html=True)
            with f5:
                rgb_str = f"R:{forensics['r_mean']} G:{forensics['g_mean']} B:{forensics['b_mean']}"
                st.markdown(f'<div class="stat-box"><div class="stat-value" style="font-size:0.85rem">{rgb_str}</div><div class="stat-label">RGB CHANNELS</div></div>', unsafe_allow_html=True)

            st.markdown("""
            <div class="forensic-box" style="margin-top:0.8rem;">
            📌 FORENSIC NOTES: &nbsp;
            High noise = possible GAN artifacts &nbsp;|&nbsp;
            Low symmetry = possible face manipulation &nbsp;|&nbsp;
            Color variance = lighting inconsistency
            </div>""", unsafe_allow_html=True)

        # Add to history
        add_to_history(uploaded_img.name, label, fake_prob, confidence)

    else:
        st.markdown("""
        <div class="card" style="text-align:center;padding:3rem;">
            <div style="font-size:4rem;margin-bottom:1rem;">🖼️</div>
            <div style="font-family:'Orbitron',monospace;font-size:1rem;color:#4a9eff;letter-spacing:2px;">
                UPLOAD AN IMAGE TO BEGIN ANALYSIS
            </div>
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.8rem;color:#2a5a7c;margin-top:0.8rem;">
                Supports: JPG · PNG · WEBP &nbsp;·&nbsp; GradCAM · Forensics · Gauge included
            </div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# TAB 2 — BATCH DETECTION
# ══════════════════════════════════════════════

with tab2:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<p class="section-header">📦 Batch Image Detection — Analyze Multiple Images at Once</p>', unsafe_allow_html=True)

    batch_files = st.file_uploader(
        "Upload multiple images",
        type=["jpg","jpeg","png","webp"],
        accept_multiple_files=True,
        key="batch_imgs"
    )

    if batch_files:
        st.markdown(f'<div class="stat-box" style="margin-bottom:1rem;"><div class="stat-value">{len(batch_files)}</div><div class="stat-label">IMAGES QUEUED FOR ANALYSIS</div></div>', unsafe_allow_html=True)

        if st.button("🚀 RUN BATCH ANALYSIS"):
            model, device = get_model()
            batch_results = []
            progress = st.progress(0)
            status   = st.empty()

            for i, f in enumerate(batch_files):
                status.markdown(f'<div style="font-family:\'Share Tech Mono\',monospace;color:#4a9eff;font-size:0.85rem;">Analyzing: {f.name} ({i+1}/{len(batch_files)})</div>', unsafe_allow_html=True)
                img = Image.open(f).convert("RGB")
                fake_prob, _, _ = predict(img, model, device)
                real_prob  = 1 - fake_prob
                label      = "FAKE" if fake_prob >= threshold else "REAL"
                confidence = fake_prob * 100 if label == "FAKE" else real_prob * 100
                batch_results.append({
                    "filename"  : f.name,
                    "label"     : label,
                    "fake_prob" : fake_prob,
                    "real_prob" : real_prob,
                    "confidence": confidence,
                    "img"       : img
                })
                add_to_history(f.name, label, fake_prob, confidence)
                progress.progress((i+1)/len(batch_files))

            status.empty()
            progress.empty()

            # Summary stats
            fake_count = sum(1 for r in batch_results if r["label"] == "FAKE")
            real_count = len(batch_results) - fake_count

            st.markdown('<hr class="glow-divider">', unsafe_allow_html=True)
            st.markdown('<p class="section-header">📊 Batch Summary</p>', unsafe_allow_html=True)

            s1, s2, s3, s4 = st.columns(4)
            with s1:
                st.markdown(f'<div class="stat-box"><div class="stat-value">{len(batch_results)}</div><div class="stat-label">TOTAL ANALYZED</div></div>', unsafe_allow_html=True)
            with s2:
                st.markdown(f'<div class="stat-box"><div class="stat-value" style="color:#ff4444">{fake_count}</div><div class="stat-label">FAKES FOUND</div></div>', unsafe_allow_html=True)
            with s3:
                st.markdown(f'<div class="stat-box"><div class="stat-value" style="color:#00ff88">{real_count}</div><div class="stat-label">REAL IMAGES</div></div>', unsafe_allow_html=True)
            with s4:
                rate = fake_count / len(batch_results) * 100
                st.markdown(f'<div class="stat-box"><div class="stat-value" style="color:#ffaa00">{rate:.0f}%</div><div class="stat-label">FAKE RATE</div></div>', unsafe_allow_html=True)

            # Results grid
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<p class="section-header">🖼 Results Grid</p>', unsafe_allow_html=True)

            cols = st.columns(4)
            for i, r in enumerate(batch_results):
                with cols[i % 4]:
                    thumb = r["img"].resize((200, 200), Image.BILINEAR)
                    st.image(thumb, use_container_width=True)
                    color = "#ff4444" if r["label"] == "FAKE" else "#00ff88"
                    st.markdown(
                        f'<div style="text-align:center;font-family:\'Share Tech Mono\',monospace;'
                        f'font-size:0.72rem;color:{color};margin-top:2px;">'
                        f'{r["label"]} · {r["fake_prob"]*100:.0f}%<br>'
                        f'<span style="color:#4a7a9b;font-size:0.65rem;">{r["filename"][:18]}</span></div>',
                        unsafe_allow_html=True
                    )

            # PDF Export
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<hr class="glow-divider">', unsafe_allow_html=True)
            st.markdown('<p class="section-header">📄 Export Report</p>', unsafe_allow_html=True)

            pdf_bytes = generate_pdf_report(batch_results)
            if pdf_bytes:
                st.download_button(
                    label="⬇ DOWNLOAD PDF REPORT",
                    data=pdf_bytes,
                    file_name=f"deepshield_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf"
                )
            else:
                st.info("Install reportlab for PDF export: `pip install reportlab`")

    else:
        st.markdown("""
        <div class="card" style="text-align:center;padding:3rem;">
            <div style="font-size:4rem;margin-bottom:1rem;">📦</div>
            <div style="font-family:'Orbitron',monospace;font-size:1rem;color:#4a9eff;letter-spacing:2px;">
                UPLOAD MULTIPLE IMAGES FOR BATCH ANALYSIS
            </div>
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.8rem;color:#2a5a7c;margin-top:0.8rem;">
                Analyze 10, 20, 50+ images at once · Get summary stats · Export PDF report
            </div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# TAB 3 — VIDEO DETECTION
# ══════════════════════════════════════════════

with tab3:
    st.markdown("<br>", unsafe_allow_html=True)
    uploaded_video = st.file_uploader("Upload a video", type=["mp4","avi","mov","mkv"], key="vid")

    if uploaded_video:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(uploaded_video.read())
            tmp_path = tmp.name

        st.markdown('<p class="section-header">🎬 Uploaded Video</p>', unsafe_allow_html=True)
        st.video(uploaded_video)

        cap = cv2.VideoCapture(tmp_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps          = cap.get(cv2.CAP_PROP_FPS)
        duration     = total_frames / fps if fps > 0 else 0

        st.markdown('<hr class="glow-divider">', unsafe_allow_html=True)
        i1, i2, i3 = st.columns(3)
        with i1:
            st.markdown(f'<div class="stat-box"><div class="stat-value">{total_frames}</div><div class="stat-label">TOTAL FRAMES</div></div>', unsafe_allow_html=True)
        with i2:
            st.markdown(f'<div class="stat-box"><div class="stat-value">{fps:.0f}</div><div class="stat-label">FPS</div></div>', unsafe_allow_html=True)
        with i3:
            st.markdown(f'<div class="stat-box"><div class="stat-value">{duration:.1f}s</div><div class="stat-label">DURATION</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        frame_indices = np.linspace(0, total_frames - 1, frames_to_sample, dtype=int)
        model, device = get_model()

        fake_scores, frame_imgs, frame_labels = [], [], []
        progress_bar = st.progress(0)
        status_text  = st.empty()

        for i, frame_idx in enumerate(frame_indices):
            status_text.markdown(f'<div style="font-family:\'Share Tech Mono\',monospace;color:#4a9eff;font-size:0.85rem;">Analyzing frame {i+1}/{frames_to_sample}</div>', unsafe_allow_html=True)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(frame_rgb)
            fake_prob, _, _ = predict(frame_pil, model, device)
            fake_scores.append(fake_prob)
            flabel = "FAKE" if fake_prob >= threshold else "REAL"
            frame_labels.append(flabel)
            thumb = frame_pil.resize((160, 90), Image.BILINEAR)
            frame_imgs.append((thumb, fake_prob, flabel))
            progress_bar.progress((i+1)/frames_to_sample)

        cap.release()
        os.unlink(tmp_path)
        status_text.empty()
        progress_bar.empty()

        avg_fake = np.mean(fake_scores)
        avg_real = 1 - avg_fake
        final_label = "FAKE" if avg_fake >= threshold else "REAL"
        confidence  = avg_fake * 100 if final_label == "FAKE" else avg_real * 100
        fake_frame_count = sum(1 for l in frame_labels if l == "FAKE")

        st.markdown('<hr class="glow-divider">', unsafe_allow_html=True)
        vr1, vr2 = st.columns([2,1])
        with vr1:
            st.markdown('<p class="section-header">🎯 Overall Verdict</p>', unsafe_allow_html=True)
            st.markdown(result_html(final_label, confidence, avg_fake, avg_real), unsafe_allow_html=True)
        with vr2:
            st.markdown('<p class="section-header">🎯 Gauge</p>', unsafe_allow_html=True)
            st.image(draw_gauge(avg_fake), use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)
        s1,s2,s3,s4 = st.columns(4)
        with s1: st.markdown(f'<div class="stat-box"><div class="stat-value" style="color:#ff4444">{avg_fake*100:.1f}%</div><div class="stat-label">AVG FAKE PROB</div></div>', unsafe_allow_html=True)
        with s2: st.markdown(f'<div class="stat-box"><div class="stat-value" style="color:#00ff88">{avg_real*100:.1f}%</div><div class="stat-label">AVG REAL PROB</div></div>', unsafe_allow_html=True)
        with s3: st.markdown(f'<div class="stat-box"><div class="stat-value" style="color:#ff4444">{fake_frame_count}</div><div class="stat-label">FAKE FRAMES</div></div>', unsafe_allow_html=True)
        with s4: st.markdown(f'<div class="stat-box"><div class="stat-value" style="color:#00ff88">{frames_to_sample-fake_frame_count}</div><div class="stat-label">REAL FRAMES</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<p class="section-header">🖼 Frame Analysis</p>', unsafe_allow_html=True)
        cols = st.columns(5)
        for idx, (thumb, prob, flabel) in enumerate(frame_imgs):
            with cols[idx % 5]:
                st.image(thumb, use_container_width=True)
                color = "#ff4444" if flabel == "FAKE" else "#00ff88"
                st.markdown(f'<div style="text-align:center;font-family:\'Share Tech Mono\',monospace;font-size:0.7rem;color:{color};margin-top:2px;">{flabel} · {prob*100:.0f}%</div>', unsafe_allow_html=True)

        add_to_history(uploaded_video.name, final_label, avg_fake, confidence)

    else:
        st.markdown("""
        <div class="card" style="text-align:center;padding:3rem;">
            <div style="font-size:4rem;margin-bottom:1rem;">🎬</div>
            <div style="font-family:'Orbitron',monospace;font-size:1rem;color:#4a9eff;letter-spacing:2px;">
                UPLOAD A VIDEO TO BEGIN ANALYSIS
            </div>
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.8rem;color:#2a5a7c;margin-top:0.8rem;">
                MP4 · AVI · MOV · MKV &nbsp;·&nbsp; Frame-by-frame analysis with gauge meter
            </div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# TAB 4 — DETECTION HISTORY
# ══════════════════════════════════════════════

with tab4:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<p class="section-header">📋 Detection History Log</p>', unsafe_allow_html=True)

    if st.session_state.history:
        # Summary bar
        h1, h2, h3 = st.columns(3)
        with h1:
            st.markdown(f'<div class="stat-box"><div class="stat-value">{st.session_state.total_scans}</div><div class="stat-label">TOTAL SCANS</div></div>', unsafe_allow_html=True)
        with h2:
            st.markdown(f'<div class="stat-box"><div class="stat-value" style="color:#ff4444">{st.session_state.total_fake}</div><div class="stat-label">FAKES DETECTED</div></div>', unsafe_allow_html=True)
        with h3:
            st.markdown(f'<div class="stat-box"><div class="stat-value" style="color:#00ff88">{st.session_state.total_real}</div><div class="stat-label">REAL CONFIRMED</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Fake rate chart
        if len(st.session_state.history) >= 2:
            st.markdown('<p class="section-header">📈 Scan History Chart</p>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(10, 2.5), facecolor="#080c14")
            ax.set_facecolor("#0d1626")
            probs = [h["fake_prob"]*100 for h in reversed(st.session_state.history)]
            colors_list = ["#ff4444" if p >= threshold*100 else "#00ff88" for p in probs]
            ax.bar(range(len(probs)), probs, color=colors_list, alpha=0.8, width=0.6)
            ax.axhline(y=threshold*100, color="#ffaa00", linestyle="--", linewidth=1, alpha=0.7, label=f"Threshold ({threshold*100:.0f}%)")
            ax.set_xlabel("Scan #", color="#4a7a9b", fontsize=9)
            ax.set_ylabel("Fake %", color="#4a7a9b", fontsize=9)
            ax.tick_params(colors="#4a7a9b", labelsize=8)
            ax.spines[:].set_color("#1a3a5c")
            ax.legend(facecolor="#0d1626", edgecolor="#1a3a5c", labelcolor="#8ab4d4", fontsize=8)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<p class="section-header">🕐 Recent Scans</p>', unsafe_allow_html=True)

        for item in st.session_state.history:
            css_class = "history-fake" if item["label"] == "FAKE" else "history-real"
            badge     = f'<span class="badge-fake">🚨 FAKE</span>' if item["label"] == "FAKE" else f'<span class="badge-real">✅ REAL</span>'
            st.markdown(f"""
            <div class="history-item {css_class}">
                <div>
                    <span style="font-family:'Share Tech Mono',monospace;font-size:0.8rem;color:#8ab4d4;">{item['filename']}</span>
                    &nbsp;&nbsp;{badge}
                </div>
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.75rem;color:#4a7a9b;">
                    {item['fake_prob']*100:.1f}% fake &nbsp;·&nbsp; {item['time']}
                </div>
            </div>""", unsafe_allow_html=True)

        if st.button("🗑 CLEAR HISTORY"):
            st.session_state.history = []
            st.session_state.total_scans = 0
            st.session_state.total_fake  = 0
            st.session_state.total_real  = 0
            st.rerun()

    else:
        st.markdown("""
        <div class="card" style="text-align:center;padding:3rem;">
            <div style="font-size:4rem;margin-bottom:1rem;">📋</div>
            <div style="font-family:'Orbitron',monospace;font-size:1rem;color:#4a9eff;letter-spacing:2px;">
                NO SCANS YET
            </div>
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.8rem;color:#2a5a7c;margin-top:0.8rem;">
                History is recorded automatically when you analyze images or videos
            </div>
        </div>""", unsafe_allow_html=True)


# Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown('<hr class="glow-divider">', unsafe_allow_html=True)
st.markdown('<div style="text-align:center;font-family:\'Share Tech Mono\',monospace;font-size:0.7rem;color:#1a3a5c;padding:0.5rem;">DEEPSHIELD v2.0 &nbsp;·&nbsp; GRADCAM · FORENSICS · BATCH · HISTORY · PDF EXPORT &nbsp;·&nbsp; EFFICIENTNET-B4</div>', unsafe_allow_html=True)
