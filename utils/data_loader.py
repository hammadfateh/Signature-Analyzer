import os
import glob
import random
import itertools
import cv2
import numpy as np
from utils.config import RAW_DATA_DIR, TEST_IMAGES_DIR
from preprocessing.image_cleaner import preprocess_signature


def get_image_files(folder_path):
    """Folder ke andar se tamam valid image files dhoondta hai."""
    extensions = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.bmp")
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(folder_path, ext)))
    return sorted(files)


def create_demo_dataset_if_empty():
    """
    Agar aapne abhi tak Kaggle/CEDAR dataset download nahi kiya, to yeh function
    testing ke liye 6 writers ka sample dataset (genuine + forged) auto-generate kar dega.
    """
    existing_writers = [
        d for d in os.listdir(RAW_DATA_DIR)
        if os.path.isdir(os.path.join(RAW_DATA_DIR, d))
    ]
    if len(existing_writers) >= 3:
        return  # Real dataset pehle se mojood hai

    print("[INFO] dataset/raw khali hai. Pipeline test karne ke liye 6 writers ka demo dataset banaya ja raha hai...")
    sample_path = os.path.join(TEST_IMAGES_DIR, "sample_sig.jpg")
    base_img = cv2.imread(sample_path)

    for w_idx in range(1, 7):
        writer_dir = os.path.join(RAW_DATA_DIR, f"writer_{w_idx:03d}")
        gen_dir = os.path.join(writer_dir, "genuine")
        forg_dir = os.path.join(writer_dir, "forged")
        os.makedirs(gen_dir, exist_ok=True)
        os.makedirs(forg_dir, exist_ok=True)

        # Har writer ke liye unique canvas banayein
        canvas = np.ones((200, 400, 3), dtype=np.uint8) * 255
        if base_img is not None and w_idx == 1:
            canvas = cv2.resize(base_img, (400, 200))
        else:
            cv2.putText(
                canvas, f"Sign_{w_idx}", (40 + w_idx * 10, 120),
                cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 2.0, (20, 20, 20), 3
            )

        # 5 Genuine variations (natural slight rotation/shift)
        for i in range(1, 6):
            angle = random.uniform(-3, 3)
            M = cv2.getRotationMatrix2D((200, 100), angle, 1.0)
            gen_img = cv2.warpAffine(canvas, M, (400, 200), borderValue=(255, 255, 255))
            cv2.imwrite(os.path.join(gen_dir, f"g_{i:02d}.png"), gen_img)

        # 5 Forged variations (heavy distortion / wrong slant / broken strokes)
        for i in range(1, 6):
            angle = random.choice([-18, -14, 15, 20])
            M = cv2.getRotationMatrix2D((200, 100), angle, random.uniform(0.75, 1.25))
            forg_img = cv2.warpAffine(canvas, M, (400, 200), borderValue=(255, 255, 255))
            cv2.line(forg_img, (50, 100 + i * 8), (350, 90 - i * 5), (20, 20, 20), 2)
            cv2.imwrite(os.path.join(forg_dir, f"f_{i:02d}.png"), forg_img)


def split_writers(seed=42):
    """
    Writers ko strictly disjoint Train (70%), Val (15%), aur Test (15%) mein split karta hai
    taake koi Data Leakage na ho.
    """
    create_demo_dataset_if_empty()

    writers = sorted([
        os.path.join(RAW_DATA_DIR, d)
        for d in os.listdir(RAW_DATA_DIR)
        if os.path.isdir(os.path.join(RAW_DATA_DIR, d))
    ])

    random.seed(seed)
    random.shuffle(writers)

    total = len(writers)
    train_end = max(1, int(0.70 * total))
    val_end = max(train_end + 1, int(0.85 * total))

    train_writers = writers[:train_end]
    val_writers = writers[train_end:val_end]
    test_writers = writers[val_end:]

    return train_writers, val_writers, test_writers


def generate_pairs_for_writers(writer_dirs, max_pairs_per_writer=20):
    """
    Diye gaye writers ke folders se balanced Positive (1.0) aur Negative (0.0)
    preprocessed image pairs banata hai.

    Returns:
        pairs_a (np.ndarray): Shape (N, 128, 256, 1)
        pairs_b (np.ndarray): Shape (N, 128, 256, 1)
        labels  (np.ndarray): Shape (N,) -> 1.0 (Genuine Pair), 0.0 (Forged Pair)
    """
    pairs_a, pairs_b, labels = [], [], []

    for w_dir in writer_dirs:
        gen_files = get_image_files(os.path.join(w_dir, "genuine"))
        forg_files = get_image_files(os.path.join(w_dir, "forged"))

        if len(gen_files) < 2 or len(forg_files) < 1:
            continue

        # Ek writer ki images ko ek hi baar preprocess karke cache karein (Fast execution)
        gen_tensors = [preprocess_signature(f) for f in gen_files]
        forg_tensors = [preprocess_signature(f) for f in forg_files]

        # 1. Positive Pairs: (Genuine, Genuine) -> Label 1.0
        pos_combos = list(itertools.combinations(gen_tensors, 2))
        random.shuffle(pos_combos)
        pos_combos = pos_combos[:max_pairs_per_writer]

        # 2. Negative Pairs: (Genuine, Forged) -> Label 0.0
        neg_combos = list(itertools.product(gen_tensors, forg_tensors))
        random.shuffle(neg_combos)
        neg_combos = neg_combos[:len(pos_combos)]  # 1:1 exact balance

        for img1, img2 in pos_combos:
            pairs_a.append(img1)
            pairs_b.append(img2)
            labels.append(1.0)

        for img1, img2 in neg_combos:
            pairs_a.append(img1)
            pairs_b.append(img2)
            labels.append(0.0)

    return (
        np.array(pairs_a, dtype=np.float32),
        np.array(pairs_b, dtype=np.float32),
        np.array(labels, dtype=np.float32),
    )