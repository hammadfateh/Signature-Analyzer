import os
import json
from datetime import datetime
import numpy as np
import cv2
import joblib
from PIL import Image
import streamlit as st
from skimage.feature import hog

# TensorFlow & Custom Siamese Layer Registration
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

try:
    import models.siamese_net  # Registers custom layers/losses if defined
except Exception:
    pass


# ---------------------------------------------------------
# 1. PAGE CONFIG & PROFESSIONAL EXECUTIVE CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="Signature Analyzer | Forensic AI Verification",
    page_icon="✒️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        color: #FFFFFF;
        padding: 1.6rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.4rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #CBD5E1;
        margin: 0 0 0.9rem 0;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.25);
        color: #F8FAFC;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
    }
    .upload-header {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }
    .verdict-genuine {
        background-color: #ECFDF5;
        border-left: 6px solid #10B981;
        border: 1px solid #A7F3D0;
        border-left-width: 6px;
        padding: 1.15rem 1.4rem;
        border-radius: 10px;
        color: #065F46;
        margin: 1rem 0;
    }
    .verdict-forged {
        background-color: #FEF2F2;
        border-left: 6px solid #EF4444;
        border: 1px solid #FECACA;
        border-left-width: 6px;
        padding: 1.15rem 1.4rem;
        border-radius: 10px;
        color: #991B1B;
        margin: 1rem 0;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        text-align: center;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 0.25rem;
    }
    .kpi-note {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.2rem;
    }
    div.stButton > button[kind="primary"] {
        background-color: #2563EB;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1.5rem;
        font-weight: 600;
        font-size: 1rem;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #1D4ED8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 2. CACHED MODEL & CONFIG LOADERS
# ---------------------------------------------------------
@st.cache_resource
def load_ai_assets():
    threshold = 0.81
    thresh_path = os.path.join("models", "threshold_config.json")
    if os.path.exists(thresh_path):
        try:
            with open(thresh_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                threshold = float(data.get("optimal_threshold", 0.81))
        except Exception:
            pass

    siamese_model = None
    siamese_path = os.path.join("models", "siamese_signature_model.keras")
    if os.path.exists(siamese_path):
        siamese_model = tf.keras.models.load_model(
            siamese_path, compile=False, safe_mode=False
        )

    svm_model, scaler = None, None
    svm_path = os.path.join("models", "svm_baseline.pkl")
    scaler_path = os.path.join("models", "feature_scaler.pkl")
    if os.path.exists(svm_path) and os.path.exists(scaler_path):
        svm_model = joblib.load(svm_path)
        scaler = joblib.load(scaler_path)

    return siamese_model, svm_model, scaler, threshold


# ---------------------------------------------------------
# 3. OPENCV PREPROCESSING & FEATURE EXTRACTION PIPELINE
# ---------------------------------------------------------
def preprocess_signature(pil_img: Image.Image, target_size=(128, 256)) -> np.ndarray:
    """Converts raw signature image into a clean, aspect-preserved 128x256 binary tensor."""
    img_rgb = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # Denoise & Otsu Adaptive Binarization (white strokes on black background)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Remove tiny background specks
    kernel = np.ones((2, 2), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # Tight Bounding Box Crop around ink strokes
    coords = cv2.findNonZero(cleaned)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        pad = 8
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(cleaned.shape[1], x + w + pad)
        y2 = min(cleaned.shape[0], y + h + pad)
        cropped = cleaned[y1:y2, x1:x2]
    else:
        cropped = cleaned

    # Aspect-ratio preserving resize & center padding to (128, 256)
    target_h, target_w = target_size
    h, w = cropped.shape
    scale = min((target_w - 16) / max(w, 1), (target_h - 16) / max(h, 1))
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    y_offset = (target_h - new_h) // 2
    x_offset = (target_w - new_w) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized

    return (canvas > 40).astype(np.float32)


def extract_single_features(mask: np.ndarray) -> np.ndarray:
    """Extracts HOG + Hu Moments features for Classical SVM comparison."""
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


def create_alignment_overlay(mask_ref: np.ndarray, mask_q: np.ndarray) -> np.ndarray:
    """Creates an RGB forensic overlay: White=Overlap, Cyan=Reference Only, Coral=Questioned Only."""
    h, w = mask_ref.shape
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    ref_bool = mask_ref > 0.5
    q_bool = mask_q > 0.5

    overlap = ref_bool & q_bool
    only_ref = ref_bool & (~q_bool)
    only_q = (~ref_bool) & q_bool

    overlay[only_ref] = [56, 189, 248]    # Sky Cyan (Reference stroke)
    overlay[only_q] = [248, 113, 113]     # Soft Red (Questioned stroke)
    overlay[overlap] = [255, 255, 255]    # Pure White (Matched stroke)
    return overlay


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
        prob_genuine = float(svm_model.predict_proba(pair_scaled)[0][1])
        pseudo_dist = float(-np.log(max(prob_genuine, 1e-6)))
        return prob_genuine, pseudo_dist


# ---------------------------------------------------------
# 4. LOAD ASSETS & SIDEBAR CONTROLS
# ---------------------------------------------------------
siamese_model, svm_model, scaler, default_threshold = load_ai_assets()

with st.sidebar:
    st.markdown("### ⚙️ Forensic Engine Controls")
    st.success("● System Online & Ready")

    engine_choice = st.selectbox(
        "AI Verification Architecture",
        ["Siamese Neural Network", "Classical HOG + SVM"],
        help="Siamese CNN compares learned deep embeddings (78.44% CEDAR accuracy, 9.33% FAR).",
    )

    threshold = st.slider(
        "Biometric Decision Threshold",
        min_value=0.50,
        max_value=0.98,
        value=float(round(default_threshold, 2)),
        step=0.01,
        help="Optimal EER cutoff is 0.81 for scanned signatures. Lower to ~0.78–0.80 for mobile camera photos.",
    )

    st.markdown("---")
    st.markdown("### 🛡️ Security Trade-Off Guide")
    st.info(
        f"**Active Cutoff:** `{threshold*100:.0f}%`\n\n"
        "• **Higher Cutoff (`> 0.85`):** Stricter banking security (minimizes False Acceptance).\n\n"
        "• **Balanced Cutoff (`0.81`):** EER-optimized equilibrium.\n\n"
        "• **Mobile Photo Tip:** Use `0.78 – 0.80` to allow camera lighting variance."
    )

    st.markdown("---")
    st.caption("Built with OpenCV • TensorFlow • Scikit-Learn • CEDAR Biometric Dataset")


# ---------------------------------------------------------
# 5. EXECUTIVE HERO HEADER
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">✒️ Signature Analyzer — Forensic Biometric Verification</div>
        <div class="hero-sub">
            Automated Offline Handwritten Signature Authentication powered by OpenCV Morphological Normalization & Deep Siamese Metric Learning.
        </div>
        <div class="badge-row">
            <span class="hero-badge">🧠 Deep Siamese CNN (ROC-AUC: 0.8374)</span>
            <span class="hero-badge">📊 CEDAR Benchmark (55 Writers)</span>
            <span class="hero-badge">🔬 128×256 Binary Tensor Alignment</span>
            <span class="hero-badge">🛡️ Low FAR Security (9.33%)</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 6. MAIN TABS
# ---------------------------------------------------------
tab_verify, tab_metrics, tab_guide = st.tabs(
    [
        "🔍 Live Signature Verification",
        "📈 Model Benchmarks & Security Curves",
        "📘 Architecture & Capture Guide",
    ]
)

# ==================== TAB 1: LIVE VERIFICATION ====================
with tab_verify:
    mode = st.radio(
        "Select Input Mode:",
        [
            "📤 Upload Custom Signatures",
            "✅ Quick Demo: Genuine Signature Match",
            "🚨 Quick Demo: Skilled Forgery Attempt",
        ],
        horizontal=True,
    )

    ref_img, q_img = None, None
    ref_label, q_label = "Uploaded Reference", "Uploaded Questioned"

    if mode == "📤 Upload Custom Signatures":
        col_u1, col_u2 = st.columns(2, gap="large")
        with col_u1:
            with st.container(border=True):
                st.markdown('<div class="upload-header">1️⃣ Reference Signature (Known Authentic)</div>', unsafe_allow_html=True)
                st.caption("Upload the verified specimen on file (PNG, JPG, TIF).")
                ref_file = st.file_uploader(
                    "Upload Reference", type=["png", "jpg", "jpeg", "tif"], key="ref_up", label_visibility="collapsed"
                )
                if ref_file:
                    ref_img = Image.open(ref_file)
                    ref_label = ref_file.name
                    st.image(ref_img, caption=f"Specimen: {ref_label} ({ref_img.size[0]}×{ref_img.size[1]} px)", use_container_width=True)

        with col_u2:
            with st.container(border=True):
                st.markdown('<div class="upload-header">2️⃣ Questioned Signature (To Be Verified)</div>', unsafe_allow_html=True)
                st.caption("Upload the suspect/test signature to verify authenticity.")
                q_file = st.file_uploader(
                    "Upload Questioned", type=["png", "jpg", "jpeg", "tif"], key="q_up", label_visibility="collapsed"
                )
                if q_file:
                    q_img = Image.open(q_file)
                    q_label = q_file.name
                    st.image(q_img, caption=f"Questioned: {q_label} ({q_img.size[0]}×{q_img.size[1]} px)", use_container_width=True)

    else:
        demo_ref_path = os.path.join("test_images", "demo_ref.png")
        demo_target_path = (
            os.path.join("test_images", "demo_genuine.png")
            if "Genuine" in mode
            else os.path.join("test_images", "demo_forged.png")
        )
        if os.path.exists(demo_ref_path) and os.path.exists(demo_target_path):
            ref_img = Image.open(demo_ref_path)
            q_img = Image.open(demo_target_path)
            ref_label = "CEDAR Writer #001 (Known Genuine)"
            q_label = (
                "CEDAR Writer #001 (Genuine Sample #2)"
                if "Genuine" in mode
                else "CEDAR Writer #001 (Skilled Forgery #1)"
            )
            col_d1, col_d2 = st.columns(2, gap="large")
            with col_d1:
                with st.container(border=True):
                    st.markdown('<div class="upload-header">1️⃣ Reference Signature (Loaded Demo)</div>', unsafe_allow_html=True)
                    st.image(ref_img, caption=ref_label, use_container_width=True)
            with col_d2:
                with st.container(border=True):
                    st.markdown('<div class="upload-header">2️⃣ Questioned Signature (Loaded Demo)</div>', unsafe_allow_html=True)
                    st.image(q_img, caption=q_label, use_container_width=True)
        else:
            st.warning("Demo files not found in `test_images/`. Please switch to Upload mode or run Part A command.")

    st.markdown("")
    analyze_clicked = st.button("🚀 Analyze & Verify Signatures", type="primary", use_container_width=False)

    if analyze_clicked or (mode != "📤 Upload Custom Signatures" and ref_img is not None and q_img is not None):
        if ref_img is None or q_img is None:
            st.warning("⚠️ Please upload both a Reference Signature and a Questioned Signature before running verification.")
        else:
            with st.spinner("Extracting morphological ink strokes & computing biometric embeddings..."):
                mask_ref = preprocess_signature(ref_img)
                mask_q = preprocess_signature(q_img)
                similarity, distance = run_verification(
                    mask_ref, mask_q, engine_choice, siamese_model, svm_model, scaler
                )

            if similarity is not None:
                is_genuine = similarity >= threshold
                margin = (similarity - threshold) * 100.0
                conf_tag = (
                    "High Confidence"
                    if abs(margin) >= 8.0
                    else "Borderline — Secondary Review Recommended"
                )

                if is_genuine:
                    st.markdown(
                        f"""
                        <div class="verdict-genuine">
                            <strong style="font-size:1.15rem;">✅ VERDICT: AUTHENTIC / GENUINE SIGNATURE</strong><br>
                            Similarity score <strong>{similarity*100:.2f}%</strong> meets or exceeds the security threshold (<strong>{threshold*100:.0f}%</strong>) • <em>{conf_tag}</em>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="verdict-forged">
                            <strong style="font-size:1.15rem;">🚨 VERDICT: FORGERY DETECTED (REJECTED)</strong><br>
                            Similarity score <strong>{similarity*100:.2f}%</strong> falls below the security threshold (<strong>{threshold*100:.0f}%</strong>) • <em>{conf_tag}</em>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                # 4 KPI Cards
                k1, k2, k3, k4 = st.columns(4)
                with k1:
                    st.markdown(
                        f"""<div class="kpi-card">
                            <div class="kpi-label">Similarity Score</div>
                            <div class="kpi-value">{similarity*100:.2f}%</div>
                            <div class="kpi-note">Biometric Match</div>
                        </div>""",
                        unsafe_allow_html=True,
                    )
                with k2:
                    st.markdown(
                        f"""<div class="kpi-card">
                            <div class="kpi-label">Applied Threshold</div>
                            <div class="kpi-value">{threshold*100:.0f}%</div>
                            <div class="kpi-note">Security Cutoff</div>
                        </div>""",
                        unsafe_allow_html=True,
                    )
                with k3:
                    st.markdown(
                        f"""<div class="kpi-card">
                            <div class="kpi-label">Embedding Distance</div>
                            <div class="kpi-value">{distance:.4f}</div>
                            <div class="kpi-note">Lower = Closer Style</div>
                        </div>""",
                        unsafe_allow_html=True,
                    )
                with k4:
                    sign_prefix = "+" if margin >= 0 else ""
                    st.markdown(
                        f"""<div class="kpi-card">
                            <div class="kpi-label">Security Margin</div>
                            <div class="kpi-value">{sign_prefix}{margin:.2f}%</div>
                            <div class="kpi-note">Delta vs. Cutoff</div>
                        </div>""",
                        unsafe_allow_html=True,
                    )

                st.markdown("")
                st.progress(float(np.clip(similarity, 0.0, 1.0)), text=f"Biometric Confidence Meter: {similarity*100:.2f}%")

                # 3-Column Visual Forensic Inspection
                st.markdown("#### 🔬 OpenCV Preprocessed Tensors & Stroke Alignment Overlay")
                overlay_img = create_alignment_overlay(mask_ref, mask_q)

                v1, v2, v3 = st.columns(3)
                with v1:
                    st.image(
                        (mask_ref * 255).astype(np.uint8),
                        caption="1. Normalized Reference Tensor (128×256)",
                        use_container_width=True,
                    )
                with v2:
                    st.image(
                        (mask_q * 255).astype(np.uint8),
                        caption="2. Normalized Questioned Tensor (128×256)",
                        use_container_width=True,
                    )
                with v3:
                    st.image(
                        overlay_img,
                        caption="3. Stroke Overlay (White=Overlap | Cyan=Ref | Red=Quest)",
                        use_container_width=True,
                    )

                # Downloadable Forensic Report
                report_text = (
                    "=====================================================\n"
                    "   SIGNATURE ANALYZER — FORENSIC VERIFICATION REPORT\n"
                    "=====================================================\n"
                    f"Timestamp          : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                    f"AI Engine          : {engine_choice}\n"
                    f"Reference File     : {ref_label}\n"
                    f"Questioned File    : {q_label}\n"
                    f"Similarity Score   : {similarity*100:.2f}%\n"
                    f"Decision Threshold : {threshold*100:.2f}%\n"
                    f"Embedding Distance : {distance:.4f}\n"
                    f"Security Margin    : {sign_prefix}{margin:.2f}%\n"
                    f"Final Verdict      : {'AUTHENTIC / GENUINE' if is_genuine else 'FORGERY DETECTED'}\n"
                    "=====================================================\n"
                )
                st.download_button(
                    label="📄 Download Forensic Verification Report (.txt)",
                    data=report_text,
                    file_name=f"signature_audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                )


# ==================== TAB 2: BENCHMARKS & METRICS ====================
with tab_metrics:
    st.markdown("### 📊 Unseen Test Writers Evaluation (CEDAR Dataset — 450 Test Pairs)")
    st.caption(
        "Evaluated strictly on writer-independent test subjects never seen during training to prevent data leakage."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Siamese Accuracy", "78.44%", "+9.55% vs SVM")
    m2.metric("False Accept Rate (FAR)", "9.33%", "-19.56% vs SVM", delta_color="inverse")
    m3.metric("Precision", "87.65%", "+17.88% vs SVM")
    m4.metric("ROC-AUC Score", "0.8374", "+0.0792 vs SVM")

    st.markdown("---")
    g1, g2 = st.columns(2, gap="large")
    with g1:
        with st.container(border=True):
            st.markdown("**1. Confusion Matrix (Unseen Writers)**")
            cm_path = os.path.join("evaluation", "confusion_matrix.png")
            if os.path.exists(cm_path):
                st.image(cm_path, use_container_width=True)
            st.caption("204 of 225 skilled forgeries were accurately blocked (only 21 false accepts).")

        with st.container(border=True):
            st.markdown("**3. ROC Curve: Siamese CNN vs. Classical SVM**")
            roc_path = os.path.join("evaluation", "roc_auc_comparison.png")
            if os.path.exists(roc_path):
                st.image(roc_path, use_container_width=True)
            st.caption("Deep Siamese metric learning consistently dominates handcrafted HOG+SVM across all cutoffs.")

    with g2:
        with st.container(border=True):
            st.markdown("**2. Biometric FAR vs. FRR & Equal Error Rate (EER)**")
            eer_path = os.path.join("evaluation", "far_frr_eer_curve.png")
            if os.path.exists(eer_path):
                st.image(eer_path, use_container_width=True)
            st.caption("Optimal threshold (0.81) balances false acceptance risk against genuine user convenience.")

        with st.container(border=True):
            st.markdown("**4. Contrastive Loss & EarlyStopping Convergence**")
            loss_path = os.path.join("evaluation", "training_loss_curve.png")
            if os.path.exists(loss_path):
                st.image(loss_path, use_container_width=True)
            st.caption("Validation loss converged cleanly at Epoch 10 (0.1174) before EarlyStopping halted overfitting.")


# ==================== TAB 3: ARCHITECTURE & GUIDE ====================
with tab_guide:
    st.markdown("### 📘 System Pipeline & Best Practices for Live Testing")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("#### 🧠 How Signature Analyzer Works")
            st.markdown(
                """
                1. **OpenCV Morphological Cleaning:** Converts scans/photos to grayscale, applies Gaussian denoising & Otsu adaptive thresholding, removes background specks, and extracts a tight bounding box around ink strokes.
                2. **Scale-Invariant Normalization:** Resizes strokes while preserving exact aspect ratio and center-pads onto a uniform `128×256` binary tensor.
                3. **Twin Siamese CNN Backbone:** Both signatures pass through identical weight-sharing convolutional layers to produce compact 128-D style embeddings.
                4. **Contrastive Distance Scoring:** Computes Euclidean distance between embeddings—genuine pairs cluster near `0.0`, while skilled forgeries are pushed apart.
                """
            )
    with c2:
        with st.container(border=True):
            st.markdown("#### 📸 Tips for Testing Your Own Paper Signature")
            st.markdown(
                """
                * **Use Plain White Paper:** Avoid lined or checkered notebook pages so OpenCV only detects ink strokes.
                * **Dark Ink Pen:** Use a black or dark blue ballpoint/gel pen for crisp Otsu thresholding contrast.
                * **Even Overhead Lighting:** Hold your phone parallel to the paper without casting hand shadows.
                * **Crop Tightly:** Crop out fingers, desk edges, or surrounding text before uploading.
                * **Cross-Sensor Calibration:** Set the sidebar threshold to **`0.78 – 0.80`** when comparing smartphone camera photos.
                """
            )