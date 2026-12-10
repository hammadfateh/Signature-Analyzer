import os
import cv2
import numpy as np
from PIL import Image
import streamlit as st
from utils.config import EVAL_DIR, SIAMESE_MODEL_PATH
from models.siamese_net import load_trained_siamese_model
from predict import get_saved_threshold, verify_signature_pair


# =========================================================
# 1. PAGE CONFIGURATION & CUSTOM STYLING
# =========================================================
st.set_page_config(
    page_title="Signature Analyzer | Offline AI Verification",
    page_icon="✍️",
    layout="wide",
)

st.title("✍️ Signature Analyzer — Offline Handwritten Signature Verification")
st.caption(
    "Biometric Document Security System | Powered by OpenCV, Siamese Neural Networks & Classical SVM (100% Offline Inference)"
)


# =========================================================
# 2. CACHED MODEL LOADER (Fast Startup & Zero Reload Lag)
# =========================================================
@st.cache_resource
def get_cached_siamese_model():
    if os.path.exists(SIAMESE_MODEL_PATH):
        return load_trained_siamese_model(SIAMESE_MODEL_PATH)
    return None


def pil_to_bgr(uploaded_file):
    """Streamlit UploadedFile ko OpenCV BGR NumPy array mein convert karta hai."""
    pil_img = Image.open(uploaded_file).convert("RGB")
    rgb_array = np.array(pil_img)
    return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)


# =========================================================
# 3. SIDEBAR CONTROLS (Model & Biometric Threshold Settings)
# =========================================================
with st.sidebar:
    st.header("⚙️ Verification Settings")

    st.success("🟢 System Status: 100% Offline Ready")

    model_choice = st.selectbox(
        "Select AI Verification Engine",
        options=["Siamese Neural Network", "Classical ML (HOG + SVM)"],
        index=0,
        help="Siamese CNN deep embeddings use karta hai; SVM classical handcrafted HOG/Hu features use karta hai.",
    )

    default_th = get_saved_threshold()
    threshold = st.slider(
        "Biometric Decision Threshold",
        min_value=0.10,
        max_value=0.99,
        value=float(default_th),
        step=0.01,
        help="High threshold = Strict security (Low FAR). Low threshold = Lenient acceptance (Low FRR).",
    )

    st.markdown("---")
    st.markdown("**Security Trade-Off Guide:**")
    st.info(
        f"• **Current Cutoff:** `{threshold*100:.0f}%`\n"
        "• Score ≥ Cutoff → **Genuine**\n"
        "• Score < Cutoff → **Forged**"
    )


# =========================================================
# 4. MAIN TABS: LIVE VERIFICATION & VIVA ANALYTICS
# =========================================================
tab_verify, tab_analytics = st.tabs(
    ["🔍 Live Signature Verification", "📊 Model Evaluation & Biometric Metrics"]
)

with tab_verify:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1️⃣ Reference Signature (Known Genuine)")
        ref_file = st.file_uploader(
            "Upload Reference Genuine Signature",
            type=["png", "jpg", "jpeg", "bmp", "tif"],
            key="ref_uploader",
        )
        if ref_file is not None:
            st.image(ref_file, caption="Uploaded Reference Signature")

    with col2:
        st.subheader("2️⃣ Questioned Signature (To Verify)")
        test_file = st.file_uploader(
            "Upload Questioned Signature",
            type=["png", "jpg", "jpeg", "bmp", "tif"],
            key="test_uploader",
        )
        if test_file is not None:
            st.image(test_file, caption="Uploaded Questioned Signature")

    st.markdown("---")

    verify_clicked = st.button("🚀 Analyze & Verify Signatures", type="primary")

    if verify_clicked:
        if ref_file is None or test_file is None:
            st.warning("⚠️ Kripya pehle **Reference** aur **Questioned** dono signature images upload karein.")
        else:
            try:
                with st.spinner("OpenCV preprocessing aur Deep Feature embeddings analyze ho rahe hain..."):
                    ref_bgr = pil_to_bgr(ref_file)
                    test_bgr = pil_to_bgr(test_file)
                    siamese_model = get_cached_siamese_model()

                    result = verify_signature_pair(
                        ref_image=ref_bgr,
                        test_image=test_bgr,
                        threshold=threshold,
                        model_choice=model_choice,
                        siamese_model=siamese_model,
                    )

                # -------------------------------------------------
                # Final Verdict Banner
                # -------------------------------------------------
                if result["is_genuine"]:
                    st.success(
                        f"✅ **VERDICT: GENUINE SIGNATURE** — Similarity Score ({result['similarity_percent']}%) "
                        f"meets/exceeds the security threshold ({result['threshold_used']*100:.1f}%)."
                    )
                else:
                    st.error(
                        f"🚨 **VERDICT: FORGED / MISMATCHED SIGNATURE** — Similarity Score ({result['similarity_percent']}%) "
                        f"is below the security threshold ({result['threshold_used']*100:.1f}%)."
                    )

                # -------------------------------------------------
                # Key Metrics Cards
                # -------------------------------------------------
                m1, m2, m3 = st.columns(3)
                m1.metric("Similarity Score", f"{result['similarity_percent']}%")
                m2.metric("Applied Threshold", f"{result['threshold_used']*100:.1f}%")
                if result["euclidean_distance"] is not None:
                    m3.metric("Embedding Distance", f"{result['euclidean_distance']:.4f}")
                else:
                    m3.metric("Engine Used", "HOG + RBF SVM")

                st.write("**Similarity Confidence Meter:**")
                st.progress(min(100, max(0, int(result["similarity_percent"]))))

                # -------------------------------------------------
                # Preprocessed OpenCV Masks Comparison
                # -------------------------------------------------
                st.markdown("### 🔬 OpenCV Preprocessed Binary Tensors (128×256)")
                p1, p2 = st.columns(2)
                with p1:
                    st.image(
                        result["ref_preview"],
                        caption="Cleaned & Cropped Reference Mask",
                        clamp=True,
                    )
                with p2:
                    st.image(
                        result["test_preview"],
                        caption="Cleaned & Cropped Questioned Mask",
                        clamp=True,
                    )

            except ValueError as ve:
                st.warning(f"⚠️ Input Validation Warning: {ve}")
            except Exception as e:
                st.error(f"❌ Verification Error: {e}")


# =========================================================
# 5. TAB 2: EVALUATION GRAPHS (For Professor & Viva Demo)
# =========================================================
with tab_analytics:
    st.subheader("📈 Benchmark Evaluation & Security Trade-Off Curves")
    st.write(
        "Yeh graphs `python train.py` ke zariye unseen test writers par generate kiye gaye hain:"
    )

    g1, g2 = st.columns(2)
    cm_path = os.path.join(EVAL_DIR, "confusion_matrix.png")
    eer_path = os.path.join(EVAL_DIR, "far_frr_eer_curve.png")
    roc_path = os.path.join(EVAL_DIR, "roc_auc_comparison.png")
    loss_path = os.path.join(EVAL_DIR, "training_loss_curve.png")

    with g1:
        if os.path.exists(cm_path):
            st.image(cm_path, caption="Confusion Matrix (Unseen Test Writers)")
        if os.path.exists(roc_path):
            st.image(roc_path, caption="ROC-AUC Comparison: Siamese CNN vs. Classical SVM")

    with g2:
        if os.path.exists(eer_path):
            st.image(eer_path, caption="FAR vs. FRR Trade-Off & Equal Error Rate (EER)")
        if os.path.exists(loss_path):
            st.image(loss_path, caption="Siamese Contrastive Loss Curve")