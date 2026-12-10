import os
import json
import inspect
import numpy as np
import cv2
import joblib
from PIL import Image
import streamlit as st
from skimage.feature import hog
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. PAGE CONFIG & EXACT UI STYLING (ONLY BACKGROUND UPDATED)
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

    footer {visibility: hidden;}
    [data-testid="stDecoration"] {display: none;}
    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* Attractive Modern Ambient Mesh + Subtle Dot-Grid Background */
    .stApp {
        background-color: #F4F6FB;
        background-image:
            radial-gradient(circle at 10% 10%, rgba(91, 80, 236, 0.16) 0%, transparent 42%),
            radial-gradient(circle at 90% 15%, rgba(17, 148, 136, 0.14) 0%, transparent 40%),
            radial-gradient(circle at 85% 88%, rgba(99, 91, 255, 0.14) 0%, transparent 45%),
            radial-gradient(circle at 15% 90%, rgba(14, 165, 233, 0.11) 0%, transparent 42%),
            radial-gradient(rgba(91, 80, 236, 0.12) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 100% 100%, 100% 100%, 26px 26px;
        background-attachment: fixed;
        color: #141B3A;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }

    /* Deep Midnight Navy Sidebar (#141B3A) */
    section[data-testid="stSidebar"] {
        background-color: #141B3A !important;
        border-right: none !important;
    }
    section[data-testid="stSidebar"] .stMarkdown p {
        color: #F8FAFC;
    }

    /* White Selectbox with Crisp Black Text & Arrow */
    section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 12px !important;
        min-height: 44px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] div,
    section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] span,
    section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] input,
    section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] p {
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSelectbox"] svg,
    section[data-testid="stSidebar"] [data-testid="stSelectbox"] svg path {
        fill: #0F172A !important;
        color: #0F172A !important;
    }

    /* Dropdown Menu Options (White Card + Black Text) */
    div[data-baseweb="popover"] > div,
    ul[data-baseweb="menu"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
    }
    ul[data-baseweb="menu"] li[role="option"],
    ul[data-baseweb="menu"] li[role="option"] * {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
        font-weight: 600 !important;
    }
    ul[data-baseweb="menu"] li[role="option"]:hover,
    ul[data-baseweb="menu"] li[role="option"]:hover *,
    ul[data-baseweb="menu"] li[aria-selected="true"],
    ul[data-baseweb="menu"] li[aria-selected="true"] * {
        background-color: #EEF2FF !important;
        color: #141B3A !important;
        -webkit-text-fill-color: #141B3A !important;
    }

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

    /* Rounded Pill Tabs */
    div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
        background: transparent !important;
        border-bottom: none !important;
        gap: 0.85rem !important;
        margin-bottom: 1rem !important;
    }
    div[data-testid="stTabs"] div[data-baseweb="tab-border"],
    div[data-testid="stTabs"] div[data-baseweb="tab-highlight"] {
        display: none !important;
        height: 0 !important;
        background: transparent !important;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
        padding: 0.65rem 1.55rem !important;
        height: auto !important;
        color: #334155 !important;
        font-weight: 700 !important;
        font-size: 0.92rem !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04) !important;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"] * {
        color: inherit !important;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #141B3A !important;
        border-color: #141B3A !important;
        color: #FFFFFF !important;
    }

    div[role="radiogroup"] {
        background: #FFFFFF;
        padding: 0.5rem 0.9rem;
        border-radius: 14px;
        border: 1px solid #E2E8F0;
        margin-bottom: 1rem;
    }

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
# 2. LIGHTWEIGHT THRESHOLD LOADER & SAFE MODEL LOADER (UNCHANGED)
# ---------------------------------------------------------
def get_default_threshold() -> float:
    thresh_path = os.path.join("models", "threshold_config.json")
    if os.path.exists(thresh_path):
        try:
            with open(thresh_path, "r", encoding="utf-8") as f:
                return float(json.load(f).get("optimal_threshold", 0.81))
        except Exception:
            pass
    return 0.81


@st.cache_resource(show_spinner=False)
def load_ai_assets():
    siamese_model, svm_model, scaler, load_err = None, None, None, None
    try:
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
        import tensorflow as tf

        custom_objs = {}
        try:
            import models.siamese_net as snet
            for name, obj in inspect.getmembers(snet):
                if inspect.isfunction(obj) or inspect.isclass(obj):
                    custom_objs[name] = obj
        except Exception:
            pass

        siamese_path = os.path.join("models", "siamese_signature_model.keras")
        if os.path.exists(siamese_path):
            try:
                siamese_model = tf.keras.models.load_model(
                    siamese_path,
                    custom_objects=custom_objs or None,
                    compile=False,
                    safe_mode=False,
                )
            except TypeError:
                siamese_model = tf.keras.models.load_model(
                    siamese_path,
                    custom_objects=custom_objs or None,
                    compile=False,
                )
    except Exception as e:
        load_err = f"Siamese CNN load warning: {e}"

    try:
        svm_path = os.path.join("models", "svm_baseline.pkl")
        scaler_path = os.path.join("models", "feature_scaler.pkl")
        if os.path.exists(svm_path) and os.path.exists(scaler_path):
            svm_model = joblib.load(svm_path)
            scaler = joblib.load(scaler_path)
    except Exception as e:
        load_err = f"{load_err or ''} | SVM load warning: {e}"

    return siamese_model, svm_model, scaler, load_err


# ---------------------------------------------------------
# 3. OPENCV PREPROCESSING & INFERENCE (UNCHANGED)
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
            st.error("Siamese Neural Network could not be loaded on this server. Try switching AI model to Classical HOG + SVM in the left sidebar.")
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
        prob_genuine = float(svm_model.predict_proba(pair_scaled)[0][1])
        pseudo_dist = float(-np.log(max(prob_genuine, 1e-6)))
        return prob_genuine, pseudo_dist


def build_white_ring_svg(score_pct: float, is_genuine: bool) -> str:
    label = "MATCH" if is_genuine else "FORGED"
    radius = 44
    circ = 2 * np.pi * radius
    offset = circ * (1.0 - np.clip(score_pct / 100.0, 0.0, 1.0))
    return f"""
    <svg width="114" height="114" viewBox="0 0 114 114" style="flex-shrink:0;">
        <circle cx="57" cy="57" r="{radius}" fill="none" stroke="rgba(255,255,255,0.28)" stroke-width="10" />
        <circle cx="57" cy="57" r="{radius}" fill="none" stroke="#FFFFFF" stroke-width="10"
                stroke-dasharray="{circ:.2f}" stroke-dashoffset="{offset:.2f}"
                stroke-linecap="round" transform="rotate(-90 57 57)" />
        <text x="57" y="54" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif"
              font-size="18" font-weight="800" fill="#FFFFFF">{score_pct:.1f}%</text>
        <text x="57" y="71" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif"
              font-size="9.5" font-weight="700" letter-spacing="0.8" fill="#FFFFFF">{label}</text>
    </svg>
    """


# ---------------------------------------------------------
# 4. DYNAMIC PER-SIGNATURE GRAPHS (UNCHANGED)
# ---------------------------------------------------------
def render_live_signature_graphs(mask_ref: np.ndarray, mask_q: np.ndarray, score_pct: float, req_pct: float, is_genuine: bool):
    st.markdown("")
    g_col1, g_col2 = st.columns(2, gap="large")

    # Graph 1: Left-to-Right Ink Stroke Density Wave
    with g_col1:
        st.markdown('<div class="image-panel"><div class="image-panel-title">Live Graph 1: Handwriting Stroke Wave (Left to Right)</div></div>', unsafe_allow_html=True)
        prof_ref = mask_ref.mean(axis=0) * 100.0
        prof_q = mask_q.mean(axis=0) * 100.0
        kernel = np.ones(9) / 9.0
        wave_ref = np.convolve(prof_ref, kernel, mode="same")
        wave_q = np.convolve(prof_q, kernel, mode="same")
        x_axis = np.linspace(0, 100, len(wave_ref))

        fig1, ax1 = plt.subplots(figsize=(6.2, 3.2), dpi=130)
        fig1.patch.set_facecolor("#FFFFFF")
        ax1.set_facecolor("#F8FAFC")
        ax1.plot(x_axis, wave_ref, color="#141B3A", linewidth=2.2, label="Original Signature")
        ax1.fill_between(x_axis, wave_ref, color="#141B3A", alpha=0.08)
        ax1.plot(x_axis, wave_q, color="#5B50EC", linewidth=2.2, linestyle="--", label="Checked Signature")
        ax1.fill_between(x_axis, wave_q, color="#5B50EC", alpha=0.10)
        ax1.set_xlabel("Signature Position (Start → End %)", fontsize=8.5, color="#475569")
        ax1.set_ylabel("Ink Density (%)", fontsize=8.5, color="#475569")
        ax1.tick_params(labelsize=8, colors="#475569")
        ax1.grid(True, linestyle=":", alpha=0.5, color="#CBD5E1")
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8)
        fig1.tight_layout()
        st.pyplot(fig1, use_container_width=True)
        plt.close(fig1)

    # Graph 2: Section-by-Section Stroke Match (Start, Middle, End)
    with g_col2:
        st.markdown('<div class="image-panel"><div class="image-panel-title">Live Graph 2: Section-by-Section Match (%)</div></div>', unsafe_allow_html=True)
        k_dil = np.ones((5, 5), np.uint8)
        ref_d = cv2.dilate((mask_ref > 0.5).astype(np.uint8), k_dil) > 0
        q_d = cv2.dilate((mask_q > 0.5).astype(np.uint8), k_dil) > 0

        w = mask_ref.shape[1]
        slices = [
            ("Start (Initials)", slice(0, w // 3)),
            ("Middle Strokes", slice(w // 3, 2 * w // 3)),
            ("Ending Stroke", slice(2 * w // 3, w)),
        ]
        labels, values = [], []
        for name, sl in slices:
            r_s = ref_d[:, sl]
            q_s = q_d[:, sl]
            denom = float(r_s.sum() + q_s.sum())
            if denom == 0:
                sec_score = 100.0
            else:
                dice = (2.0 * float(np.logical_and(r_s, q_s).sum()) / denom) * 100.0
                sec_score = float(np.clip(dice, 0.0, 100.0))
            labels.append(name)
            values.append(sec_score)

        fig2, ax2 = plt.subplots(figsize=(6.2, 3.2), dpi=130)
        fig2.patch.set_facecolor("#FFFFFF")
        ax2.set_facecolor("#F8FAFC")
        bar_colors = ["#5B50EC", "#119488", "#141B3A"]
        bars = ax2.bar(labels, values, color=bar_colors, width=0.48, zorder=3)
        ax2.axhline(req_pct, color="#DC2626", linestyle="--", linewidth=1.3, label=f"Passing Mark ({req_pct:.0f}%)", zorder=4)
        ax2.set_ylim(0, 112)
        ax2.set_ylabel("Section Match (%)", fontsize=8.5, color="#475569")
        ax2.tick_params(labelsize=8.5, colors="#141B3A")
        ax2.grid(axis="y", linestyle=":", alpha=0.5, color="#CBD5E1", zorder=0)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        for bar, val in zip(bars, values):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 2.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#141B3A",
            )
        ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8, loc="upper right")
        fig2.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)

    # Graph 3: Live Score vs. Security Threshold Comparison
    st.markdown('<div class="image-panel"><div class="image-panel-title">Live Graph 3: Signature Match Score vs. Security Threshold</div></div>', unsafe_allow_html=True)
    fig3, ax3 = plt.subplots(figsize=(11, 2.0), dpi=130)
    fig3.patch.set_facecolor("#FFFFFF")
    ax3.set_facecolor("#F8FAFC")
    score_color = "#0D9A6B" if is_genuine else "#DC2626"
    ax3.barh(["Checked Signature"], [score_pct], color=score_color, height=0.45, zorder=3, label=f"Your Signature ({score_pct:.1f}%)")
    ax3.axvline(req_pct, color="#141B3A", linestyle="--", linewidth=2.0, zorder=4, label=f"Required Cutoff ({req_pct:.0f}%)")
    ax3.set_xlim(0, 105)
    ax3.set_xlabel("Similarity Score (%)", fontsize=8.5, color="#475569")
    ax3.tick_params(labelsize=8.5, colors="#141B3A")
    ax3.grid(axis="x", linestyle=":", alpha=0.5, color="#CBD5E1", zorder=0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.text(min(score_pct + 1.5, 96), 0, f"{score_pct:.1f}%", va="center", fontsize=9, fontweight="bold", color=score_color)
    ax3.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8, loc="lower right")
    fig3.tight_layout()
    st.pyplot(fig3, use_container_width=True)
    plt.close(fig3)


# ---------------------------------------------------------
# 5. RENDER SIDEBAR & TOP HERO BANNER (UNCHANGED)
# ---------------------------------------------------------
default_threshold = get_default_threshold()

with st.sidebar:
    st.markdown(
        """
        <div style="margin-bottom:1.1rem;">
            <div style="font-size:1.35rem; font-weight:800; color:#FFFFFF; display:flex; align-items:center; gap:0.5rem;">
                ⚙️ Settings
            </div>
            <div style="font-size:0.86rem; color:#CBD5E1; margin-top:0.25rem; line-height:1.4;">
                Choose how strict the check should be.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div style="font-size:0.85rem; color:#CBD5E1; font-weight:600; margin-bottom:0.25rem;">AI model</div>', unsafe_allow_html=True)
    engine_choice = st.selectbox(
        "AI model",
        ["Siamese Neural Network", "Classical HOG + SVM"],
        label_visibility="collapsed",
    )

    st.markdown("")
    threshold_placeholder = st.empty()
    threshold = st.slider(
        "Strictness",
        min_value=0.50,
        max_value=0.98,
        value=float(round(default_threshold, 2)),
        step=0.01,
        label_visibility="collapsed",
    )
    threshold_placeholder.markdown(
        f'<div style="font-size:0.88rem; color:#E2E8F0; font-weight:600; margin-bottom:0.2rem;">Strictness: {threshold:.2f}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div style="background-color:#222B4C; border:1px solid #36426E; border-radius:14px; padding:1rem 1.15rem; margin-top:0.9rem; line-height:1.65;">
            <div style="font-size:0.92rem; font-weight:700; color:#FFFFFF;">Passing score: {threshold*100:.0f}%</div>
            <div style="font-size:0.84rem; color:#CBD5E1;">81%: best for scans</div>
            <div style="font-size:0.84rem; color:#CBD5E1;">90%+: bank-grade</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="hero-banner">
        <div>
            <div class="hero-title">✒️ Signature Analyzer</div>
            <div class="hero-sub">Check if a signature is genuine or forged in 3 steps.</div>
        </div>
        <div class="ready-pill">
            <span class="ready-dot"></span> Ready
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.spinner("Initializing AI models..."):
    siamese_model, svm_model, scaler, load_err = load_ai_assets()

if load_err:
    st.warning(load_err)


# ---------------------------------------------------------
# 6. PILL NAVIGATION TABS
# ---------------------------------------------------------
tab_verify, tab_eval = st.tabs(
    [
        "Verify a signature",
        "Accuracy and test results",
    ]
)

# ==================== TAB 1: VERIFY A SIGNATURE ====================
with tab_verify:
    mode = st.radio(
        "Input Source",
        [
            "📤 Upload Signatures",
            "✅ Genuine Example",
            "🚨 Forged Example",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )

    ref_img, q_img = None, None

    if mode == "📤 Upload Signatures":
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.markdown(
                """
                <div class="upload-card">
                    <div class="upload-step">Step 1</div>
                    <div class="upload-title">Original signature</div>
                    <div class="upload-desc">Upload the known real signature sample.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            ref_file = st.file_uploader(
                "Original signature",
                type=["png", "jpg", "jpeg", "tif"],
                key="ref_up",
                label_visibility="collapsed",
            )
            if ref_file:
                ref_img = Image.open(ref_file)
                st.image(ref_img, caption=ref_file.name, use_container_width=True)

        with col2:
            st.markdown(
                """
                <div class="upload-card">
                    <div class="upload-step">Step 2</div>
                    <div class="upload-title">Signature to check</div>
                    <div class="upload-desc">Upload the signature you want to verify.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            q_file = st.file_uploader(
                "Signature to check",
                type=["png", "jpg", "jpeg", "tif"],
                key="q_up",
                label_visibility="collapsed",
            )
            if q_file:
                q_img = Image.open(q_file)
                st.image(q_img, caption=q_file.name, use_container_width=True)
    else:
        demo_ref = os.path.join("test_images", "demo_ref.png")
        demo_q = (
            os.path.join("test_images", "demo_genuine.png")
            if "Genuine" in mode
            else os.path.join("test_images", "demo_forged.png")
        )
        if os.path.exists(demo_ref) and os.path.exists(demo_q):
            ref_img = Image.open(demo_ref)
            q_img = Image.open(demo_q)
            c1, c2 = st.columns(2, gap="large")
            with c1:
                st.markdown('<div class="upload-card"><div class="upload-step">Step 1</div><div class="upload-title">Original signature (Writer #001)</div></div>', unsafe_allow_html=True)
                st.image(ref_img, use_container_width=True)
            with c2:
                title_2 = "Signature to check (Genuine)" if "Genuine" in mode else "Signature to check (Forged)"
                st.markdown(f'<div class="upload-card"><div class="upload-step">Step 2</div><div class="upload-title">{title_2}</div></div>', unsafe_allow_html=True)
                st.image(q_img, use_container_width=True)

    st.markdown("")
    check_clicked = st.button("Step 3: Check Signature", type="primary")

    if check_clicked or (mode != "📤 Upload Signatures" and ref_img is not None and q_img is not None):
        if ref_img is None or q_img is None:
            st.warning("Please upload both signatures first.")
        else:
            with st.spinner("Analyzing signature strokes..."):
                mask_ref = preprocess_signature(ref_img)
                mask_q = preprocess_signature(q_img)
                similarity, distance = run_verification(
                    mask_ref, mask_q, engine_choice, siamese_model, svm_model, scaler
                )

            if similarity is not None:
                score_pct = similarity * 100.0
                req_pct = threshold * 100.0
                is_genuine = similarity >= threshold
                ring_svg = build_white_ring_svg(score_pct, is_genuine)

                st.markdown("")
                if is_genuine:
                    st.markdown(
                        f"""
                        <div class="verdict-banner-genuine">
                            <div>
                                <div class="verdict-heading">
                                    <span>✔</span> Genuine signature: match confirmed
                                </div>
                                <p class="verdict-text">
                                    The handwriting matches closely. {score_pct:.1f}% passes the required {req_pct:.0f}%.
                                </p>
                            </div>
                            {ring_svg}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="verdict-banner-forged">
                            <div>
                                <div class="verdict-heading">
                                    <span>✖</span> Forgery warning: signatures do not match
                                </div>
                                <p class="verdict-text">
                                    The match score is only {score_pct:.1f}%, which is below the required {req_pct:.0f}%.
                                </p>
                            </div>
                            {ring_svg}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                k1, k2, k3 = st.columns(3, gap="medium")
                with k1:
                    st.markdown(
                        f"""
                        <div class="kpi-indigo">
                            <div class="kpi-top">Match score</div>
                            <div class="kpi-big">{score_pct:.1f}%</div>
                            <div class="kpi-bottom">Higher = closer</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with k2:
                    st.markdown(
                        f"""
                        <div class="kpi-navy">
                            <div class="kpi-top">Required score</div>
                            <div class="kpi-big">{req_pct:.0f}%</div>
                            <div class="kpi-bottom">Set in sidebar</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with k3:
                    st.markdown(
                        f"""
                        <div class="kpi-teal">
                            <div class="kpi-top">Difference</div>
                            <div class="kpi-big">{distance:.4f}</div>
                            <div class="kpi-bottom">Lower = better</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                bar_width = float(np.clip(score_pct, 0.0, 100.0))
                st.markdown(
                    f"""
                    <div class="confidence-card">
                        <div class="confidence-label">Overall match confidence: {score_pct:.1f}%</div>
                        <div class="progress-track">
                            <div class="progress-fill" style="width:{bar_width:.1f}%;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                v1, v2 = st.columns(2, gap="large")
                with v1:
                    st.markdown('<div class="image-panel"><div class="image-panel-title">Cleaned Original Signature (128×256)</div></div>', unsafe_allow_html=True)
                    st.image((mask_ref * 255).astype(np.uint8), use_container_width=True)
                with v2:
                    st.markdown('<div class="image-panel"><div class="image-panel-title">Cleaned Checked Signature (128×256)</div></div>', unsafe_allow_html=True)
                    st.image((mask_q * 255).astype(np.uint8), use_container_width=True)

                # Dynamic Live Graphs for Uploaded Signatures
                render_live_signature_graphs(mask_ref, mask_q, score_pct, req_pct, is_genuine)


# ==================== TAB 2: ACCURACY AND TEST RESULTS (UNCHANGED) ====================
with tab_eval:
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        st.markdown('<div class="kpi-indigo"><div class="kpi-top">Siamese Accuracy</div><div class="kpi-big">78.44%</div><div class="kpi-bottom">+9.55% vs SVM</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown('<div class="kpi-navy"><div class="kpi-top">False Accept Rate</div><div class="kpi-big">9.33%</div><div class="kpi-bottom">3x safer than SVM</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown('<div class="kpi-teal"><div class="kpi-top">Precision</div><div class="kpi-big">87.65%</div><div class="kpi-bottom">High reliability</div></div>', unsafe_allow_html=True)
    with m4:
        st.markdown('<div class="kpi-indigo"><div class="kpi-top">ROC-AUC Score</div><div class="kpi-big">0.8374</div><div class="kpi-bottom">Unseen CEDAR writers</div></div>', unsafe_allow_html=True)

    st.markdown("")
    g1, g2 = st.columns(2, gap="large")
    with g1:
        st.markdown('<div class="image-panel"><div class="image-panel-title">Confusion Matrix (Unseen Test Writers)</div></div>', unsafe_allow_html=True)
        if os.path.exists("evaluation/confusion_matrix.png"):
            st.image("evaluation/confusion_matrix.png", use_container_width=True)

        st.markdown('<div class="image-panel"><div class="image-panel-title">ROC Curve: Deep Siamese vs. Classical SVM</div></div>', unsafe_allow_html=True)
        if os.path.exists("evaluation/roc_auc_comparison.png"):
            st.image("evaluation/roc_auc_comparison.png", use_container_width=True)

    with g2:
        st.markdown('<div class="image-panel"><div class="image-panel-title">FAR vs. FRR Trade-Off & EER (0.81)</div></div>', unsafe_allow_html=True)
        if os.path.exists("evaluation/far_frr_eer_curve.png"):
            st.image("evaluation/far_frr_eer_curve.png", use_container_width=True)

        st.markdown('<div class="image-panel"><div class="image-panel-title">Siamese Network Training & Validation Loss</div></div>', unsafe_allow_html=True)
        if os.path.exists("evaluation/training_loss_curve.png"):
            st.image("evaluation/training_loss_curve.png", use_container_width=True)