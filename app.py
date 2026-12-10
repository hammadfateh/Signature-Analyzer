import os
import json
import numpy as np
import cv2
import joblib
from PIL import Image
import streamlit as st
from skimage.feature import hog

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

try:
    import models.siamese_net
except Exception:
    pass


# ---------------------------------------------------------
# 1. PAGE CONFIG & EXACT SAMPLE UI STYLING
# ---------------------------------------------------------
st.set_page_config(
    page_title="Signature Analyzer",
    page_icon="✒️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Hide default Streamlit header/footer clutter */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stDecoration"] {display: none;}
    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* Main light background */
    .stApp {
        background-color: #F3F5F9;
        color: #141B3A;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }

    /* Deep Midnight Navy Sidebar (#141B3A) */
    [data-testid="stSidebar"] {
        background-color: #141B3A;
        border-right: none;
    }
    [data-testid="stSidebar"] * {
        color: #F8FAFC;
    }
    [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {
        background-color: #222B4C;
        border: 1px solid #36426E;
        border-radius: 12px;
        color: #FFFFFF;
        padding: 0.25rem 0.4rem;
    }
    [data-testid="stSidebar"] .stSelectbox svg {
        fill: #CBD5E1;
    }

    /* Slider accent color (#5B50EC) */
    div[data-baseweb="slider"] div[role="slider"] {
        background-color: #FFFFFF !important;
        border: 3px solid #5B50EC !important;
        width: 18px !important;
        height: 18px !important;
    }

    /* Top Vibrant Indigo Hero Banner (#5B50EC) */
    .hero-banner {
        background: linear-gradient(135deg, #5B50EC 0%, #635BFF 100%);
        border-radius: 18px;
        padding: 1.55rem 2rem;
        margin-bottom: 1.25rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
        box-shadow: 0 10px 25px -8px rgba(91, 80, 236, 0.45);
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0;
        letter-spacing: -0.02em;
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: rgba(255, 255, 255, 0.88);
        margin-top: 0.3rem;
        font-weight: 500;
    }
    .ready-pill {
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #FFFFFF;
        padding: 0.42rem 1.05rem;
        border-radius: 999px;
        font-size: 0.88rem;
        font-weight: 700;
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
    }
    .ready-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background-color: #22C55E;
        display: inline-block;
    }

    /* Pill Tabs matching sample (#141B3A active, #FFFFFF inactive) */
    .stTabs [data-baseweb="tab-list"] {
        background: transparent;
        gap: 0.75rem;
        margin-bottom: 0.8rem;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.65rem 1.45rem;
        font-weight: 700;
        font-size: 0.92rem;
        color: #334155;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .stTabs [aria-selected="true"] {
        background-color: #141B3A !important;
        border-color: #141B3A !important;
        color: #FFFFFF !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Mode selector */
    div[role="radiogroup"] {
        background: #FFFFFF;
        padding: 0.5rem 0.9rem;
        border-radius: 14px;
        border: 1px solid #E2E8F0;
        margin-bottom: 1rem;
    }

    /* Clean White Upload Cards */
    .upload-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    }
    .upload-step {
        font-size: 0.76rem;
        font-weight: 700;
        color: #5B50EC;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.25rem;
    }
    .upload-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #141B3A;
    }
    .upload-desc {
        font-size: 0.85rem;
        color: #64748B;
        margin-top: 0.15rem;
    }

    [data-testid="stFileUploaderDropzone"] {
        background: #FFFFFF;
        border: 2px dashed #CBD5E1;
        border-radius: 14px;
        padding: 1.1rem;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #5B50EC;
        background: #F8FAFC;
    }

    /* Primary Button (#5B50EC) */
    div.stButton > button[kind="primary"] {
        background-color: #5B50EC;
        color: #FFFFFF;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-weight: 700;
        font-size: 0.98rem;
        box-shadow: 0 6px 16px rgba(91, 80, 236, 0.28);
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #4A3FDB;
    }

    /* Full-Width Solid Verdict Banner (#0D9A6B Genuine / #DC2626 Forged) */
    .verdict-banner-genuine {
        background-color: #0D9A6B;
        border-radius: 18px;
        padding: 1.4rem 1.8rem;
        color: #FFFFFF;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        box-shadow: 0 10px 24px -8px rgba(13, 154, 107, 0.45);
        margin-bottom: 1rem;
    }
    .verdict-banner-forged {
        background-color: #DC2626;
        border-radius: 18px;
        padding: 1.4rem 1.8rem;
        color: #FFFFFF;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        box-shadow: 0 10px 24px -8px rgba(220, 38, 38, 0.45);
        margin-bottom: 1rem;
    }
    .verdict-heading {
        font-size: 1.45rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0 0 0.35rem 0;
        display: flex;
        align-items: center;
        gap: 0.55rem;
    }
    .verdict-text {
        font-size: 0.95rem;
        color: rgba(255, 255, 255, 0.92);
        margin: 0;
    }

    /* 3 Solid Color-Coded KPI Cards (Indigo, Midnight Navy, Teal) */
    .kpi-indigo {
        background-color: #5B50EC;
        border-radius: 16px;
        padding: 1.3rem 1.5rem;
        color: #FFFFFF;
        box-shadow: 0 6px 18px -6px rgba(91, 80, 236, 0.4);
    }
    .kpi-navy {
        background-color: #141B3A;
        border-radius: 16px;
        padding: 1.3rem 1.5rem;
        color: #FFFFFF;
        box-shadow: 0 6px 18px -6px rgba(20, 27, 58, 0.35);
    }
    .kpi-teal {
        background-color: #119488;
        border-radius: 16px;
        padding: 1.3rem 1.5rem;
        color: #FFFFFF;
        box-shadow: 0 6px 18px -6px rgba(17, 148, 136, 0.4);
    }
    .kpi-top {
        font-size: 0.85rem;
        font-weight: 600;
        color: rgba(255, 255, 255, 0.85);
    }
    .kpi-big {
        font-size: 2.1rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0.2rem 0;
        line-height: 1.15;
    }
    .kpi-bottom {
        font-size: 0.82rem;
        color: rgba(255, 255, 255, 0.82);
    }

    /* White Confidence Bar Card */
    .confidence-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.2rem 1.5rem;
        margin-top: 1rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    }
    .confidence-label {
        font-size: 0.96rem;
        font-weight: 700;
        color: #141B3A;
        margin-bottom: 0.7rem;
    }
    .progress-track {
        width: 100%;
        height: 13px;
        background-color: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
    }
    .progress-fill {
        height: 100%;
        background-color: #5B50EC;
        border-radius: 999px;
    }

    /* Clean White Image Frame Cards */
    .image-panel {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.6rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    }
    .image-panel-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #141B3A;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 2. ORIGINAL DATA & MODEL LOADER (UNCHANGED)
# ---------------------------------------------------------
@st.cache_resource
def load_ai_assets():
    threshold = 0.81
    thresh_path = os.path.join("models", "threshold_config.json")
    if os.path.exists(thresh_path):
        try:
            with open(thresh_path, "r", encoding="utf-8") as f:
                threshold = float(json.load(f).get("optimal_threshold", 0.81))
        except Exception:
            pass

    siamese_model = None
    siamese_path = os.path.join("models", "siamese_signature_model.keras")
    if os.path.exists(siamese_path):
        try:
            siamese_model = tf.keras.models.load_model(
                siamese_path, compile=False, safe_mode=False
            )
        except TypeError:
            siamese_model = tf.keras.models.load_model(siamese_path, compile=False)

    svm_model, scaler = None, None
    svm_path = os.path.join("models", "svm_baseline.pkl")
    scaler_path = os.path.join("models", "feature_scaler.pkl")
    if os.path.exists(svm_path) and os.path.exists(scaler_path):
        svm_model = joblib.load(svm_path)
        scaler = joblib.load(scaler_path)

    return siamese_model, svm_model, scaler, threshold


# ---------------------------------------------------------
# 3. ORIGINAL OPENCV PREPROCESSING & INFERENCE (UNCHANGED)
# ---------------------------------------------------------
def preprocess_signature(pil_img: Image.Image, target_size=(128, 256)) -> np.ndarray:
    img_rgb = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((2, 2), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    coords = cv2.findNonZero(cleaned)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        pad = 8
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(cleaned.shape[1], x + w + pad), min(cleaned.shape[0], y + h + pad)
        cropped = cleaned[y1:y2, x1:x2]
    else:
        cropped = cleaned

    target_h, target_w = target_size
    h, w = cropped.shape
    scale = min((target_w - 16) / max(w, 1), (target_h - 16) / max(h, 1))
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    y_off, x_off = (target_h - new_h) // 2, (target_w - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized

    return (canvas > 40).astype(np.float32)


def extract_single_features(mask: np.ndarray) -> np.ndarray:
    hog_feats = hog(
        mask,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    moments = cv2.moments((mask * 255).astype(np.uint8))
    hu = cv2.HuMoments(moments).flatten()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    return np.concatenate([hog_feats, hu_log])


def run_verification(mask_ref, mask_q, engine, siamese_model, svm_model, scaler):
    if engine == "Siamese Neural Network":
        if siamese_model is None:
            st.error("Siamese model file not found in models/.")
            return None, None
        x1 = np.expand_dims(mask_ref, axis=(0, -1))
        x2 = np.expand_dims(mask_q, axis=(0, -1))
        pred = siamese_model.predict([x1, x2], verbose=0)
        distance = float(np.squeeze(pred))
        similarity = float(np.clip(np.exp(-distance), 0.0, 1.0))
        return similarity, distance
    else:
        if svm_model is None or scaler is None:
            st.error("SVM model or scaler not found in models/.")
            return None, None
        f1 = extract_single_features(mask_ref)
        f2 = extract_single_features(mask_q)
        pair_feat = np.abs(f1 - f2).reshape(1, -1)
        expected_dim = getattr(scaler, "n_features_in_", pair_feat.shape[1])
        if pair_feat.shape[1] != expected_dim:
            pair_feat = np.concatenate([f1, f2, np.abs(f1 - f2)]).reshape(1, -1)[:, :expected_dim]
        pair_scaled = scaler.transform(pair_feat)
        prob_genuine = float