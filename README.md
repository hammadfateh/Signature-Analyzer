# ✍️ Signature Analyzer — Offline Handwritten Signature Verification System

An end-to-end, **100% offline** biometric document security application that detects genuine vs. forged handwritten signatures using **OpenCV Image Preprocessing**, **Classical Machine Learning (HOG + Hu Moments + RBF SVM)**, and a **Deep Learning Siamese Neural Network** trained with **Contrastive Loss**.

---

## 🏗️ System Architecture

1. **Image Preprocessing (`preprocessing/image_cleaner.py`):**
   - Illumination normalization (division-based shadow removal)
   - Adaptive Gaussian thresholding & morphological noise filtering
   - Ruled-line suppression & ink-contour bounding-box cropping
   - Aspect-ratio-preserving padding to standardized `128 × 256 × 1` tensors

2. **Leak-Free Dataset Pipeline (`utils/data_loader.py`):**
   - Strictly **writer-disjoint** split (`70% Train / 15% Validation / 15% Test`) to prevent data leakage
   - Balanced `1:1` generation of Positive `(Genuine, Genuine)` and Negative `(Genuine, Forged)` pairs

3. **Hybrid Verification Engines:**
   - **Classical ML Baseline (`features/extractor.py`, `models/svm_model.py`):** Extracts HOG stroke-angle descriptors, 7 log-transformed Hu Moments, ink density, and bounding-box ratios, classified via an RBF-Kernel SVM.
   - **Deep Siamese CNN (`models/siamese_net.py`):** Twin shared-weight CNN backbone producing L2-normalized `128-D` style embeddings compared via Euclidean Distance and Contrastive Loss.

4. **Biometric Security Evaluation (`evaluation/metrics.py` & `train.py`):**
   - Automatically computes **FAR (False Acceptance Rate)**, **FRR (False Rejection Rate)**, **EER (Equal Error Rate)**, and **ROC-AUC**.
   - Saves high-resolution diagnostic plots (`confusion_matrix.png`, `far_frr_eer_curve.png`, `roc_auc_comparison.png`, `training_loss_curve.png`).

5. **Offline Web Dashboard (`app.py` & `predict.py`):**
   - Interactive Streamlit UI for real-time signature verification, threshold adjustment, and visual inspection of preprocessed binary tensors.

---

## 📁 Project Directory Structure

```text
Signature-Analyzer/
├── app.py                  # Streamlit offline web dashboard
├── train.py                # End-to-end training & benchmark evaluation script
├── predict.py              # Standalone inference & validation engine
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── dataset/
│   └── raw/                # Writer folders (writer_001/genuine & forged)
├── preprocessing/
│   └── image_cleaner.py    # OpenCV cleaning, line removal & tensor standardization
├── features/
│   └── extractor.py        # HOG, Hu Moments & geometric feature extraction
├── models/
│   ├── svm_model.py        # Classical RBF-SVM baseline
│   ├── siamese_net.py      # Twin Siamese CNN & Contrastive Loss
│   └── threshold_config.json # Auto-tuned EER security threshold
├── evaluation/
│   └── metrics.py          # FAR, FRR, EER, ROC-AUC & plot generator
└── utils/
    ├── config.py           # Central hyperparameters & paths
    └── data_loader.py      # Writer-disjoint splitting & pair generator