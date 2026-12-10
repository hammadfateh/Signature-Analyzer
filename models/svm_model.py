import os
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from utils.config import MODELS_DIR, SVM_MODEL_PATH, SCALER_PATH
from features.extractor import extract_pair_features, extract_batch_pair_features


def train_svm_baseline(pairs_a, pairs_b, labels):
    """
    Signature pairs par StandardScaler aur RBF-Kernel SVM train karta hai
    aur trained model ko disk par save karta hai.
    """
    print("[SVM] Pairwise HOG + Hu Moments features extract ho rahe hain...")
    X_features = extract_batch_pair_features(pairs_a, pairs_b)

    # Features ko Mean=0, Std=1 par scale karein (SVM ke liye lazmi hai)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_features)

    # RBF Kernel SVM train karein (probability=True taake similarity score mil sake)
    print("[SVM] RBF Support Vector Machine train ho raha hai...")
    svm_clf = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42)
    svm_clf.fit(X_scaled, labels)

    # Models save karein
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(svm_clf, SVM_MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"[SVM] Model saved successfully -> {SVM_MODEL_PATH}")

    return svm_clf, scaler


def predict_svm_pair(tensor_a, tensor_b, svm_clf=None, scaler=None):
    """
    Do preprocessed signature tensors ke liye SVM similarity probability (0.0 - 1.0) deta hai.
    """
    if svm_clf is None or scaler is None:
        svm_clf = joblib.load(SVM_MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)

    pair_feat = extract_pair_features(tensor_a, tensor_b).reshape(1, -1)
    pair_scaled = scaler.transform(pair_feat)

    # Class 1.0 (Genuine Pair) ki probability return karein
    genuine_prob = float(svm_clf.predict_proba(pair_scaled)[0][1])
    return genuine_prob