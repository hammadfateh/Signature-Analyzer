import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Background mein graphs save karne ke liye (window block nahi hogi)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score,
)
from utils.config import EVAL_DIR


def compute_biometric_metrics(y_true, y_scores, threshold=0.70):
    """
    Given similarity scores (0.0 - 1.0) aur decision threshold par tamam
    biometric security metrics calculate karta hai.
    Convention:
      1 = Genuine Signature (Positive Class)
      0 = Forged Signature  (Negative Class)
    """
    y_true = np.array(y_true).astype(int)
    y_scores = np.array(y_scores, dtype=np.float32)
    y_pred = (y_scores >= threshold).astype(int)

    # labels=[0, 1] ensure karta hai ke matrix hamesha 2x2 bane
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Security Metrics:
    # FAR = False Accepted Forgeries / Total Forged Attempts
    far = fp / float(fp + tn) if (fp + tn) > 0 else 0.0
    # FRR = False Rejected Genuine / Total Genuine Attempts
    frr = fn / float(fn + tp) if (fn + tp) > 0 else 0.0

    accuracy = (tp + tn) / float(len(y_true)) if len(y_true) > 0 else 0.0
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    try:
        auc_score = float(roc_auc_score(y_true, y_scores))
    except ValueError:
        auc_score = 0.0

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "far": float(far),
        "frr": float(frr),
        "auc": auc_score,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "confusion_matrix": cm,
    }


def find_optimal_eer_threshold(y_true, y_scores):
    """
    0.05 se 0.95 tak thresholds check karke woh optimal point dhoondta hai
    jahan FAR aur FRR barabar (Equal Error Rate - EER) hon.
    """
    y_true = np.array(y_true).astype(int)
    y_scores = np.array(y_scores, dtype=np.float32)

    thresholds = np.linspace(0.05, 0.95, 181)
    fars, frrs = [], []

    for th in thresholds:
        m = compute_biometric_metrics(y_true, y_scores, threshold=th)
        fars.append(m["far"])
        frrs.append(m["frr"])

    fars = np.array(fars)
    frrs = np.array(frrs)

    # Jahan |FAR - FRR| sab se kam ho woh EER point hai
    eer_idx = int(np.argmin(np.abs(fars - frrs)))
    optimal_threshold = float(thresholds[eer_idx])
    eer_value = float((fars[eer_idx] + frrs[eer_idx]) / 2.0)

    return optimal_threshold, eer_value, thresholds, fars, frrs


def save_evaluation_plots(
    y_true,
    siamese_scores,
    optimal_threshold,
    history=None,
    svm_scores=None,
):
    """
    VIVA aur Report ke liye 4 high-resolution graphs evaluation/ folder mein save karta hai.
    """
    os.makedirs(EVAL_DIR, exist_ok=True)
    y_true = np.array(y_true).astype(int)

    # ---------------------------------------------------------
    # 1. Confusion Matrix Heatmap
    # ---------------------------------------------------------
    metrics = compute_biometric_metrics(y_true, siamese_scores, threshold=optimal_threshold)
    cm = metrics["confusion_matrix"]

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Forged (0)", "Predicted Genuine (1)"],
        yticklabels=["Actual Forged (0)", "Actual Genuine (1)"],
    )
    plt.title(f"Siamese Confusion Matrix (Threshold = {optimal_threshold:.2f})")
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, "confusion_matrix.png"), dpi=200)
    plt.close()

    # ---------------------------------------------------------
    # 2. FAR vs FRR Trade-off & EER Curve
    # ---------------------------------------------------------
    _, eer_val, thresholds, fars, frrs = find_optimal_eer_threshold(y_true, siamese_scores)

    plt.figure(figsize=(7, 5))
    plt.plot(thresholds, fars * 100, label="FAR (False Acceptance Rate %)", color="red", linewidth=2)
    plt.plot(thresholds, frrs * 100, label="FRR (False Rejection Rate %)", color="blue", linewidth=2)
    plt.axvline(optimal_threshold, color="green", linestyle="--", label=f"Optimal Threshold ({optimal_threshold:.2f})")
    plt.scatter([optimal_threshold], [eer_val * 100], color="black", zorder=5, label=f"EER = {eer_val*100:.2f}%")
    plt.xlabel("Decision Threshold")
    plt.ylabel("Error Rate (%)")
    plt.title("Biometric Security Trade-Off: FAR vs. FRR & Equal Error Rate")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, "far_frr_eer_curve.png"), dpi=200)
    plt.close()

    # ---------------------------------------------------------
    # 3. ROC Curve Comparison (Siamese CNN vs Classical SVM)
    # ---------------------------------------------------------
    plt.figure(figsize=(7, 5))
    fpr_s, tpr_s, _ = roc_curve(y_true, siamese_scores)
    auc_s = roc_auc_score(y_true, siamese_scores)
    plt.plot(fpr_s, tpr_s, label=f"Siamese Neural Network (AUC = {auc_s:.3f})", color="darkgreen", linewidth=2.5)

    if svm_scores is not None:
        fpr_m, tpr_m, _ = roc_curve(y_true, svm_scores)
        auc_m = roc_auc_score(y_true, svm_scores)
        plt.plot(fpr_m, tpr_m, label=f"Classical HOG + SVM (AUC = {auc_m:.3f})", color="darkorange", linestyle="--", linewidth=2)

    plt.plot([0, 1], [0, 1], color="gray", linestyle=":", label="Random Guess (AUC = 0.500)")
    plt.xlabel("False Positive Rate (FAR)")
    plt.ylabel("True Positive Rate (1 - FRR)")
    plt.title("ROC Curve: Deep Siamese Network vs. Classical SVM")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, "roc_auc_comparison.png"), dpi=200)
    plt.close()

    # ---------------------------------------------------------
    # 4. Siamese Training & Validation Loss Curve
    # ---------------------------------------------------------
    if history is not None and "loss" in history.history:
        plt.figure(figsize=(7, 5))
        plt.plot(history.history["loss"], label="Training Contrastive Loss", linewidth=2)
        if "val_loss" in history.history:
            plt.plot(history.history["val_loss"], label="Validation Contrastive Loss", linewidth=2)
        plt.xlabel("Epochs")
        plt.ylabel("Contrastive Loss")
        plt.title("Siamese Network Training & Validation Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(EVAL_DIR, "training_loss_curve.png"), dpi=200)
        plt.close()