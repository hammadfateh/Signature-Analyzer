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
# 1. PAGE CONFIG & USER-FRIENDLY MODERN DESIGN SYSTEM
# ---------------------------------------------------------
st.set_page_config(
    page_title="Signature Analyzer — Easy Signature Verification",
    page_icon="✒️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Clean web app look: hide default Streamlit clutter */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stDecoration"] {display: none;}
    header[data-testid="stHeader"] {
        background: transparent;
    }

    .stApp {
        background-color: #F8FAFC;
        color: #1E293B;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1240px;
    }

    /* Soft, Welcoming Light Sidebar */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }

    /* Friendly Top App Header */
    .welcome-banner {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 20px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.3rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
        box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04);
    }
    .brand-wrap {
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .brand-logo {
        width: 52px;
        height: 52px;
        border-radius: 16px;
        background: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%);
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.55rem;
        box-shadow: 0 8px 16px rgba(37, 99, 235, 0.22);
    }
    .app-heading {
        font-size: 1.5rem;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .app-tagline {
        font-size: 0.92rem;
        color: #64748B;
        margin-top: 0.2rem;
    }
    .ready-chip {
        background: #ECFDF5;
        color: #059669;
        border: 1px solid #A7F3D0;
        padding: 0.4rem 0.95rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
    }

    /* Friendly Pill Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: #FFFFFF;
        padding: 0.45rem;
        border-radius: 16px;
        border: 1px solid #E2E8F0;
        gap: 0.5rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 12px;
        padding: 0.6rem 1.3rem;
        font-weight: 600;
        font-size: 0.94rem;
        color: #475569;
    }
    .stTabs [aria-selected="true"] {
        background: #EFF6FF !important;
        color: #2563EB !important;
        font-weight: 700 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Mode Selector Pills */
    div[role="radiogroup"] {
        background: #FFFFFF;
        padding: 0.45rem 0.75rem;
        border-radius: 14px;
        border: 1px solid #E2E8F0;
        margin-bottom: 1rem;
    }

    /* Upload Step Cards */
    .step-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 18px;
        padding: 1.35rem 1.5rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.03);
        margin-bottom: 0.75rem;
    }
    .step-pill {
        display: inline-block;
        background: #EFF6FF;
        color: #2563EB;
        font-size: 0.76rem;
        font-weight: 700;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        margin-bottom: 0.5rem;
    }
    .step-title {
        font-size: 1.12rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.25rem;
    }
    .step-help {
        font-size: 0.88rem;
        color: #64748B;
        line-height: 1.45;
    }

    /* Friendly Dropzone */
    [data-testid="stFileUploaderDropzone"] {
        background: #F8FAFC;
        border: 2px dashed #93C5FD;
        border-radius: 16px;
        padding: 1.25rem;
        transition: all 0.2s ease;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #2563EB;
        background: #EFF6FF;
    }

    /* Big, Friendly Primary Button */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 14px;
        padding: 0.85rem 2.2rem;
        font-weight: 700;
        font-size: 1.05rem;
        box-shadow: 0 8px 20px rgba(37, 99, 235, 0.25);
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 12px 24px rgba(37, 99, 235, 0.35);
    }

    /* Clear Result Cards */
    .result-pass {
        background: #ECFDF5;
        border: 2px solid #34D399;
        border-radius: 18px;
        padding: 1.4rem 1.7rem;
        color: #065F46;
    }
    .result-fail {
        background: #FEF2F2;
        border: 2px solid #F87171;
        border-radius: 18px;
        padding: 1.4rem 1.7rem;
        color: #991B1B;
    }

    /* Easy-to-Read Metric Cards */
    .info-tile {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.2rem 1.35rem;
        box-shadow: 0 2px 12px rgba(15, 23, 42, 0.03);
    }
    .info-label {
        font-size: 0.84rem;
        font-weight: 600;
        color: #64748B;
    }
    .info-number {
        font-size: 1.85rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0.25rem 0;
    }
    .info-hint {
        font-size: 0.8rem;
        color: #64748B;
    }

    /* Clean AI Vision Card */
    .vision-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    }
    .vision-label {
        font-size: 0.92rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 2. CACHED MODEL & CONFIG LOADER (SAME CORE LOGIC)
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
# 3. OPENCV PREPROCESSING & VERIFICATION (SAME CORE LOGIC)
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
    if engine == "Siamese Neural Network (Recommended)":
        if siamese_model is None:
            st.error("AI model file not found in models/.")
            return None, None
        x1 = np.expand_dims(mask_ref, axis=(0, -1))
        x2 = np.expand_dims(mask_q, axis=(0, -1))
        pred = siamese_model.predict([x1, x2], verbose=0)
        distance = float(np.squeeze(pred))
        similarity = float(np.clip(np.exp(-distance), 0.0, 1.0))
        return similarity, distance
    else:
        if svm_model is None or scaler is None:
            st.error("Baseline model file not found in models/.")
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


def render_friendly_gauge(score_pct: float, is_genuine: bool) -> str:
    color = "#10B981" if is_genuine else "#EF4444"
    label = "MATCH" if is_genuine else "MISMATCH"
    radius = 52
    circ = 2 * np.pi * radius
    offset = circ * (1.0 - np.clip(score_pct / 100.0, 0.0, 1.0))
    return f"""
    <div style="display:flex; flex-direction:column; align-items:center; justify-content:center;">
        <svg width="136" height="136" viewBox="0 0 136 136">
            <circle cx="68" cy="68" r="{radius}" fill="none" stroke="#E2E8F0" stroke-width="11" />
            <circle cx="68" cy="68" r="{radius}" fill="none" stroke="{color}" stroke-width="11"
                    stroke-dasharray="{circ:.2f}" stroke-dashoffset="{offset:.2f}"
                    stroke-linecap="round" transform="rotate(-90 68 68)" />
            <text x="68" y="65" text-anchor="middle" font-family="Inter, sans-serif"
                  font-size="22" font-weight="800" fill="#0F172A">{score_pct:.1f}%</text>
            <text x="68" y="85" text-anchor="middle" font-family="Inter, sans-serif"
                  font-size="10" font-weight="700" letter-spacing="0.8" fill="{color}">{label}</text>
        </svg>
    </div>
    """


# ---------------------------------------------------------
# 4. LOAD ASSETS & EASY SIDEBAR CONTROLS
# ---------------------------------------------------------
siamese_model, svm_model, scaler, default_threshold = load_ai_assets()

with st.sidebar:
    st.markdown("### ⚙️ Easy Settings")
    st.caption("Adjust how strict the signature check should be.")

    engine_choice = st.selectbox(
        "Choose AI Model",
        [
            "Siamese Neural Network (Recommended)",
            "Classical HOG + SVM (Baseline)",
        ],
        help="Siamese Neural Network is our primary deep learning model (more accurate on real handwriting).",
    )

    threshold = st.slider(
        "Strictness Level (Passing Score)",
        min_value=0.50,
        max_value=0.98,
        value=float(round(default_threshold, 2)),
        step=0.01,
        help="81% is the recommended default. Lower slightly to 78%–80% for phone camera photos.",
    )

    st.markdown("---")
    st.markdown("### 💡 Quick Tips")
    st.info(
        f"**Current Passing Score:** `{threshold*100:.0f}%`\n\n"
        "• **81% (Default):** Best balance for scanned signatures.\n\n"
        "• **78% – 80%:** Recommended if you take a photo with your mobile camera.\n\n"
        "• **Plain White Paper:** Gives the cleanest and most accurate result."
    )


# ---------------------------------------------------------
# 5. FRIENDLY WELCOME HEADER
# ---------------------------------------------------------
st.markdown(
    """
    <div class="welcome-banner">
        <div class="brand-wrap">
            <div class="brand-logo">✒️</div>
            <div>
                <h1 class="app-heading">Signature Analyzer</h1>
                <div class="app-tagline">Check if a handwritten signature is genuine or forged in 3 simple steps.</div>
            </div>
        </div>
        <div class="ready-chip">● Ready to Verify</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 6. MAIN TABS (CLEAN & INTUITIVE)
# ---------------------------------------------------------
tab_verify, tab_results = st.tabs(
    [
        "🔍 Verify a Signature",
        "📊 Accuracy & Test Results",
    ]
)

# ==================== TAB 1: VERIFY A SIGNATURE ====================
with tab_verify:
    mode = st.radio(
        "How would you like to test?",
        [
            "📤 Upload Your Own Signatures",
            "✅ Try a Genuine Example (1-Click)",
            "🚨 Try a Forged Example (1-Click)",
        ],
        horizontal=True,
    )

    ref_img, q_img = None, None

    if mode == "📤 Upload Your Own Signatures":
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.markdown(
                """
                <div class="step-card">
                    <span class="step-pill">Step 1 of 2</span>
                    <div class="step-title">Upload Original Signature</div>
                    <div class="step-help">Choose a clear photo or scan of the person's real, trusted signature.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            ref_file = st.file_uploader(
                "Upload Original Signature",
                type=["png", "jpg", "jpeg", "tif"],
                key="ref_up",
                label_visibility="collapsed",
            )
            if ref_file:
                ref_img = Image.open(ref_file)
                st.image(ref_img, caption=f"Original: {ref_file.name}", use_container_width=True)

        with col2:
            st.markdown(
                """
                <div class="step-card">
                    <span class="step-pill">Step 2 of 2</span>
                    <div class="step-title">Upload Signature to Check</div>
                    <div class="step-help">Choose the signature you want to verify against the original above.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            q_file = st.file_uploader(
                "Upload Signature to Check",
                type=["png", "jpg", "jpeg", "tif"],
                key="q_up",
                label_visibility="collapsed",
            )
            if q_file:
                q_img = Image.open(q_file)
                st.image(q_img, caption=f"To Check: {q_file.name}", use_container_width=True)

        if not ref_file and not q_file:
            st.info("👆 **Start here:** Upload both signature images above, or select **Try a Genuine / Forged Example** to see an instant demo.")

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
                st.markdown(
                    '<div class="step-card"><span class="step-pill">Example 1</span><div class="step-title">Original Signature (Writer #001)</div></div>',
                    unsafe_allow_html=True,
                )
                st.image(ref_img, use_container_width=True)
            with c2:
                title_2 = "Second Genuine Signature (Same Person)" if "Genuine" in mode else "Forged Signature Attempt (Different Person)"
                st.markdown(
                    f'<div class="step-card"><span class="step-pill">Example 2</span><div class="step-title">{title_2}</div></div>',
                    unsafe_allow_html=True,
                )
                st.image(q_img, use_container_width=True)

    st.markdown("")
    check_btn = st.button("🔍 Check Signature Authenticity", type="primary")

    if check_btn or (mode != "📤 Upload Your Own Signatures" and ref_img is not None and q_img is not None):
        if ref_img is None or q_img is None:
            st.warning("⚠️ Please upload **both** signature images before clicking **Check Signature Authenticity**.")
        else:
            with st.spinner("Cleaning background noise and comparing handwriting strokes..."):
                mask_ref = preprocess_signature(ref_img)
                mask_q = preprocess_signature(q_img)
                similarity, distance = run_verification(
                    mask_ref, mask_q, engine_choice, siamese_model, svm_model, scaler
                )

            if similarity is not None:
                is_genuine = similarity >= threshold
                st.markdown("---")

                # Clear Plain-English Verdict + Visual Ring
                left_res, right_res = st.columns([3, 1], vertical_alignment="center")
                with left_res:
                    if is_genuine:
                        st.markdown(
                            f"""
                            <div class="result-pass">
                                <div style="font-size:1.45rem; font-weight:800; margin-bottom:0.35rem;">
                                    ✅ Genuine Signature — Match Confirmed
                                </div>
                                <div style="font-size:0.98rem; line-height:1.5;">
                                    The handwriting patterns match closely with a <strong>{similarity*100:.1f}%</strong> match score, which passes the required <strong>{threshold*100:.0f}%</strong> security mark.
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"""
                            <div class="result-fail">
                                <div style="font-size:1.45rem; font-weight:800; margin-bottom:0.35rem;">
                                    🚨 Forgery Warning — Signatures Do Not Match
                                </div>
                                <div style="font-size:0.98rem; line-height:1.5;">
                                    The match score is only <strong>{similarity*100:.1f}%</strong>, which is below the required <strong>{threshold*100:.0f}%</strong> security mark. Significant stroke differences were detected.
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                with right_res:
                    st.markdown(
                        f'<div class="info-tile" style="padding:0.6rem;">{render_friendly_gauge(similarity*100, is_genuine)}</div>',
                        unsafe_allow_html=True,
                    )

                st.markdown("")
                # 3 Easy-to-Understand Metric Cards
                m1, m2, m3 = st.columns(3, gap="medium")
                with m1:
                    st.markdown(
                        f"""
                        <div class="info-tile">
                            <div class="info-label">Match Score</div>
                            <div class="info-number">{similarity*100:.1f}%</div>
                            <div class="info-hint">Higher score = closer handwriting match</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with m2:
                    st.markdown(
                        f"""
                        <div class="info-tile">
                            <div class="info-label">Required Passing Score</div>
                            <div class="info-number">{threshold*100:.0f}%</div>
                            <div class="info-hint">Adjustable in the left sidebar</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with m3:
                    st.markdown(
                        f"""
                        <div class="info-tile">
                            <div class="info-label">Difference Distance</div>
                            <div class="info-number">{distance:.4f}</div>
                            <div class="info-hint">Lower number = fewer stroke differences</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.markdown("")
                st.progress(float(np.clip(similarity, 0.0, 1.0)), text=f"Overall Match Confidence: {similarity*100:.1f}%")

                # Friendly Explanation of OpenCV Preprocessed Images
                st.markdown("#### 👁️ How the AI Sees Both Signatures (Cleaned Ink View)")
                st.caption("Paper background and shadows are automatically removed so only the pen strokes are compared.")

                v1, v2 = st.columns(2, gap="large")
                with v1:
                    st.markdown('<div class="vision-card"><div class="vision-label">1. Original Signature (Cleaned)</div></div>', unsafe_allow_html=True)
                    st.image((mask_ref * 255).astype(np.uint8), use_container_width=True)
                with v2:
                    st.markdown('<div class="vision-card"><div class="vision-label">2. Checked Signature (Cleaned)</div></div>', unsafe_allow_html=True)
                    st.image((mask_q * 255).astype(np.uint8), use_container_width=True)


# ==================== TAB 2: ACCURACY & TEST RESULTS ====================
with tab_results:
    st.markdown("### 📊 How Accurate Is This AI?")
    st.caption("Tested on 450 unseen signature pairs from 55 real people (CEDAR Biometric Dataset).")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Overall Accuracy", "78.44%", "+9.55% better than SVM")
    k2.metric("Forgeries Blocked", "90.67%", "Only 9.33% false accepts")
    k3.metric("Precision", "87.65%", "High reliability")
    k4.metric("ROC-AUC Score", "0.8374", "Strong separation")

    st.markdown("")
    g1, g2 = st.columns(2, gap="large")
    with g1:
        st.markdown('<div class="vision-card"><div class="vision-label">1. Test Prediction Breakdown (Confusion Matrix)</div></div>', unsafe_allow_html=True)
        if os.path.exists("evaluation/confusion_matrix.png"):
            st.image("evaluation/confusion_matrix.png", use_container_width=True)
        st.caption("Shows how many forged and genuine signatures were correctly identified out of 450 tests.")

        st.markdown('<div class="vision-card"><div class="vision-label">3. Deep Learning vs. Traditional Method (ROC Curve)</div></div>', unsafe_allow_html=True)
        if os.path.exists("evaluation/roc_auc_comparison.png"):
            st.image("evaluation/roc_auc_comparison.png", use_container_width=True)
        st.caption("The higher green line proves our Siamese Neural Network outperforms traditional HOG+SVM.")

    with g2:
        st.markdown('<div class="vision-card"><div class="vision-label">2. Finding the Best Passing Score (81% Cutoff)</div></div>', unsafe_allow_html=True)
        if os.path.exists("evaluation/far_frr_eer_curve.png"):
            st.image("evaluation/far_frr_eer_curve.png", use_container_width=True)
        st.caption("Shows why 81% was chosen to balance blocking forgeries while accepting real signatures.")

        st.markdown('<div class="vision-card"><div class="vision-label">4. AI Learning Progress (Training Loss)</div></div>', unsafe_allow_html=True)
        if os.path.exists("evaluation/training_loss_curve.png"):
            st.image("evaluation/training_loss_curve.png", use_container_width=True)
        st.caption("Shows the model steadily improving during training and stopping at its best accuracy.")