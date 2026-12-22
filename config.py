"""
Central configuration for the skin disease classifier pipeline.
Edit values here instead of hunting through each script.
"""

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent

KAGGLE_DATASET_SLUG = "ismailpromus/skin-diseases-image-dataset"
RAW_DATA_DIR = PROJECT_ROOT / "skin_data"
RAW_ZIP_PATH = PROJECT_ROOT / "skin-diseases-image-dataset.zip"
IMG_CLASSES_DIR = RAW_DATA_DIR / "IMG_CLASSES"

DATASET_DIR = PROJECT_ROOT / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"
LAST_EPOCH_MODEL_PATH = CHECKPOINT_DIR / "last_epoch.pth"

EXPORT_DIR = PROJECT_ROOT / "exported"
TORCHSCRIPT_MODEL_PATH = EXPORT_DIR / "disease_model.pt"

# ── Class mapping ────────────────────────────────────────────────────────
# Maps exact Kaggle folder names -> your 4 target labels.
#
# NOTE: as shipped from your original notebook, this mapping does not
# actually correspond to the label names:
#   - "acne"    is mapped to a Psoriasis / Lichen Planus folder
#   - "normal"  is mapped to a Melanocytic Nevi (mole) folder
# Verify this against the actual folder names printed by
# `prepare_dataset.py` (or `download_data.py`) and fix before training
# on anything you intend to actually use for diagnosis-adjacent output.
CLASS_MAP = {
    "1. Eczema 1677": "eczema",
    "9. Tinea Ringworm Candidiasis and other Fungal Infections - 1.7k": "ringworm",
    "7. Psoriasis pictures Lichen Planus and related diseases - 2k": "acne",
    "5. Melanocytic Nevi (NV) - 7970": "normal",
}

NUM_CLASSES = len(set(CLASS_MAP.values()))

# ── Dataset split ────────────────────────────────────────────────────────
VAL_SPLIT = 0.2
RANDOM_SEED = 42

# ── Training hyperparameters ─────────────────────────────────────────────
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 2
EPOCHS = 50
LEARNING_RATE = 0.001
LR_STEP_SIZE = 5
LR_GAMMA = 0.5

# Require a GPU (CUDA or Apple Silicon MPS) to run training (50 epochs on
# CPU is impractically slow). Set to False if you deliberately want to allow
# plain CPU fallback.
REQUIRE_GPU = True

# Mixed-precision (fp16) training — big speedup on GPU, ignored on CPU.
USE_AMP = True

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
