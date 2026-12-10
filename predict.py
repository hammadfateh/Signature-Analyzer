import os
import json
import numpy as np
from utils.config import (
    MODELS_DIR,
    SIAMESE_MODEL_PATH,
    SVM_MODEL_PATH,
    DEFAULT_SIMILARITY_THRESHOLD,
)
from preprocessing.image_cleaner import preprocess_signature
from models.siamese_net import load_trained_siamese_model, predict_siamese_pair
from models.svm_model import predict_svm_pair


def get_saved_threshold():
    """
    Training ke waqt calculate kiya gaya optimal EER threshold load karta hai.
    Agar file na mile to config.py ka default threshold return karta hai.
    """
    threshold_file = os.path.join(MODELS_DIR, "threshold_config.json")
    if os.path.exists(threshold_file):
        try:
            with open(threshold_file, "r") as f:
                data = json.load(f)
                return float(data.get("optimal_threshold", DEFAULT_SIMILARITY_THRESHOLD))
        except Exception:
            pass
    return DEFAULT_SIMILARITY_THRESHOLD


def validate_non_blank_signature(preview_img, label="Signature"):
    """
    Check karta hai ke uploaded image mein waqai koi ink strokes mojood hain
    ya user ne bilkul khaali (blank) safha upload kar diya hai.
    """
    ink_pixels = int(np.count_nonzero(preview_img > 0))
    if ink_pixels < 35:
        raise ValueError(
            f"{label} image bilkul blank lag rahi hai (ink strokes detect nahi huin). "
            "Kripya clear signature image upload karein."
        )


def verify_signature_pair(
    ref_image,
    test_image,
    threshold=None,
    model_choice="Siamese Neural Network",
    siamese_model=None,
):
    """
    Reference Genuine Signature aur Questioned Signature ko compare karke
    complete verification dictionary return karta hai.
    """
    if threshold is None:
        threshold = get_saved_threshold()

    # 1. Dono images ko OpenCV pipeline se preprocess karein
    ref_tensor, ref_preview = preprocess_signature(ref_image, return_preview=True)
    test_tensor, test_preview = preprocess_signature(test_image, return_preview=True)

    # 2. Blank image validation
    validate_non_blank_signature(ref_preview, label="Reference Signature")
    validate_non_blank_signature(test_preview, label="Questioned Signature")

    # 3. Selected AI model se similarity aur distance nikalen
    euclidean_dist = None
    if model_choice == "Siamese Neural Network":
        if not os.path.exists(SIAMESE_MODEL_PATH):
            raise FileNotFoundError(
                "Siamese model file nahi mili! Pehle terminal mein 'python train.py' run karein."
            )
        similarity, euclidean_dist = predict_siamese_pair(
            ref_tensor, test_tensor, model=siamese_model
        )
    else:
        if not os.path.exists(SVM_MODEL_PATH):
            raise FileNotFoundError(
                "SVM model file nahi mili! Pehle terminal mein 'python train.py' run karein."
            )
        similarity = predict_svm_pair(ref_tensor, test_tensor)

    # 4. Threshold comparison se final biometric decision
    is_genuine = bool(similarity >= threshold)
    verdict = "GENUINE" if is_genuine else "FORGED"

    return {
        "verdict": verdict,
        "is_genuine": is_genuine,
        "similarity_score": round(similarity, 4),
        "similarity_percent": round(similarity * 100, 2),
        "euclidean_distance": round(euclidean_dist, 4) if euclidean_dist is not None else None,
        "threshold_used": round(float(threshold), 4),
        "model_used": model_choice,
        "ref_preview": ref_preview,
        "test_preview": test_preview,
    }