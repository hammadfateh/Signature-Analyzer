import cv2
import numpy as np
from utils.config import IMG_HEIGHT, IMG_WIDTH


def preprocess_signature(image_input, return_preview=False):
    """
    Raw signature image (scanned dataset ya lined-page mobile photo) se uneven shadows,
    notebook lines, aur page borders hata kar clean (128, 256, 1) tensor banata hai.
    """
    # ---------------------------------------------------------
    # STEP 1: Image Load Karein
    # ---------------------------------------------------------
    if isinstance(image_input, str):
        img = cv2.imread(image_input)
        if img is None:
            raise ValueError(f"Error: Image load nahi ho saki -> {image_input}")
    elif isinstance(image_input, np.ndarray):
        img = image_input.copy()
    else:
        raise TypeError("image_input ya to file path (str) hona chahiye ya NumPy array.")

    # ---------------------------------------------------------
    # STEP 2: Grayscale Conversion
    # ---------------------------------------------------------
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # ---------------------------------------------------------
    # STEP 3: Illumination Normalization (Camera Shadows Hatana)
    # ---------------------------------------------------------
    bg_blur = cv2.GaussianBlur(gray, (51, 51), 0)
    normalized_bg = cv2.divide(gray, bg_blur, scale=255)
    blurred = cv2.GaussianBlur(normalized_bg, (5, 5), 0)

    # ---------------------------------------------------------
    # STEP 4: Otsu Binarization + Image Inversion
    # ---------------------------------------------------------
    _, binary = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # ---------------------------------------------------------
    # STEP 5: Morphological Cleanup & Notebook Ruled-Line Removal
    # ---------------------------------------------------------
    img_h, img_w = binary.shape[:2]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Lambi horizontal copy lines detect karein aur subtract karein
    horiz_len = max(30, img_w // 12)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
    detected_lines = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, horiz_kernel, iterations=1)
    detected_lines = cv2.dilate(detected_lines, np.ones((3, 1), np.uint8), iterations=1)

    cleaned = cv2.subtract(cleaned, detected_lines)
    # Jahan pen stroke line ko cross karti hai wahan vertical gap repair karein
    vertical_repair = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, vertical_repair, iterations=1)

    # ---------------------------------------------------------
    # STEP 6: Smart Contour Detection (Page/Table Borders Ignore Karna)
    # ---------------------------------------------------------
    contours, _ = cv2.findContours(
        cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    valid_contours = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        touches_border = (x <= 2 or y <= 2 or (x + w) >= img_w - 2 or (y + h) >= img_h - 2)
        is_too_small = (w * h) < 20
        if not touches_border and not is_too_small:
            valid_contours.append(cnt)

    target_contours = valid_contours if len(valid_contours) > 0 else contours

    if len(target_contours) > 0:
        all_points = np.vstack(target_contours)
        x, y, w, h = cv2.boundingRect(all_points)

        margin = 8
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(img_w, x + w + margin)
        y2 = min(img_h, y + h + margin)

        cropped = cleaned[y1:y2, x1:x2]
    else:
        cropped = cleaned

    # ---------------------------------------------------------
    # STEP 7: Aspect-Ratio Preserving Resize + Symmetrical Padding
    # ---------------------------------------------------------
    crop_h, crop_w = cropped.shape[:2]
    scale = min(IMG_WIDTH / crop_w, IMG_HEIGHT / crop_h)

    new_w = max(1, int(crop_w * scale))
    new_h = max(1, int(crop_h * scale))

    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)

    pad_top = (IMG_HEIGHT - new_h) // 2
    pad_bottom = IMG_HEIGHT - new_h - pad_top
    pad_left = (IMG_WIDTH - new_w) // 2
    pad_right = IMG_WIDTH - new_w - pad_left

    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=0,
    )

    # ---------------------------------------------------------
    # STEP 8: Pixel Normalization (0.0 - 1.0)
    # ---------------------------------------------------------
    normalized = padded.astype(np.float32) / 255.0
    tensor = np.expand_dims(normalized, axis=-1)

    if return_preview:
        return tensor, padded
    return tensor