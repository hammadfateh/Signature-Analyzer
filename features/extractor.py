import cv2
import numpy as np
from skimage.feature import hog


def extract_single_features(tensor):
    """
    Preprocessed (128, 256, 1) signature tensor se classical CV features nikalta hai:
    1. HOG (Histogram of Oriented Gradients) -> Pen stroke angles aur slant
    2. Hu Moments (7 invariants) -> Global geometric shape
    3. Ink Density & Active Aspect Ratio -> Writing pressure aur proportions
    """
    # Tensor (128, 256, 1) ko 2D arrays mein convert karein
    img_2d = tensor[:, :, 0]
    img_uint8 = (img_2d * 255).astype(np.uint8)

    # ---------------------------------------------------------
    # 1. HOG Features (Stroke Direction & Curvature)
    # ---------------------------------------------------------
    hog_features = hog(
        img_2d,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )

    # ---------------------------------------------------------
    # 2. Hu Moments (7 Scale/Rotation Invariant Shape Descriptors)
    # ---------------------------------------------------------
    moments = cv2.moments(img_uint8)
    hu = cv2.HuMoments(moments).flatten()
    # Log transform lagayein taake bohat choti values normalize ho jayein
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)

    # ---------------------------------------------------------
    # 3. Geometric & Pixel Density Features
    # ---------------------------------------------------------
    total_pixels = img_2d.shape[0] * img_2d.shape[1]
    ink_pixels = np.count_nonzero(img_uint8 > 0)
    pixel_density = ink_pixels / float(total_pixels)

    coords = cv2.findNonZero(img_uint8)
    if coords is not None:
        _, _, w, h = cv2.boundingRect(coords)
        aspect_ratio = float(w) / max(1, h)
        bbox_fill_ratio = ink_pixels / float(max(1, w * h))
    else:
        aspect_ratio = 0.0
        bbox_fill_ratio = 0.0

    geometric_features = np.array(
        [pixel_density, aspect_ratio, bbox_fill_ratio], dtype=np.float32
    )

    # Tamam features ko aik 1D vector mein jorein
    return np.hstack([hog_features, hu_log, geometric_features]).astype(np.float32)


def extract_pair_features(tensor_a, tensor_b):
    """
    Do signature tensors ke darmiyan comparison feature vector banata hai:
    [Absolute Feature Difference | Euclidean Distance | Cosine Similarity]
    """
    feat_a = extract_single_features(tensor_a)
    feat_b = extract_single_features(tensor_b)

    abs_diff = np.abs(feat_a - feat_b)
    euclidean_dist = np.linalg.norm(feat_a - feat_b)

    norm_a = np.linalg.norm(feat_a)
    norm_b = np.linalg.norm(feat_b)
    cosine_sim = np.dot(feat_a, feat_b) / (norm_a * norm_b + 1e-12)

    return np.hstack([abs_diff, [euclidean_dist, cosine_sim]]).astype(np.float32)


def extract_batch_pair_features(pairs_a, pairs_b):
    """Poori dataset batch ke pairs se feature matrix (N, num_features) nikalta hai."""
    feature_list = [
        extract_pair_features(pairs_a[i], pairs_b[i])
        for i in range(len(pairs_a))
    ]
    return np.array(feature_list, dtype=np.float32)