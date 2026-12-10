import os

# ==========================================
# 1. PROJECT DIRECTORY PATHS
# ==========================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
RAW_DATA_DIR = os.path.join(DATASET_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATASET_DIR, "processed")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "val")
TEST_DIR = os.path.join(DATASET_DIR, "test")

MODELS_DIR = os.path.join(BASE_DIR, "models")
EVAL_DIR = os.path.join(BASE_DIR, "evaluation")
TEST_IMAGES_DIR = os.path.join(BASE_DIR, "test_images")

# Saved Model File Paths
SVM_MODEL_PATH = os.path.join(MODELS_DIR, "svm_baseline.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "feature_scaler.pkl")
SIAMESE_MODEL_PATH = os.path.join(MODELS_DIR, "siamese_signature_model.keras")

# ==========================================
# 2. IMAGE STANDARDIZATION SETTINGS
# ==========================================
# Signatures usually wider hotay hain, is liye 128 (Height) x 256 (Width) ideal hai
IMG_HEIGHT = 128
IMG_WIDTH = 256
IMG_CHANNELS = 1  # Grayscale / Binary mask

# ==========================================
# 3. TRAINING & HYPERPARAMETERS
# ==========================================
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 0.0005
CONTRASTIVE_MARGIN = 1.0  # Positive aur Negative pairs ke darmiyan minimum distance

# ==========================================
# 4. BIOMETRIC VERIFICATION THRESHOLD
# ==========================================
# Similarity score (0.0 se 1.0) is threshold se upar ho to GENUINE, warna FORGED
DEFAULT_SIMILARITY_THRESHOLD = 0.70