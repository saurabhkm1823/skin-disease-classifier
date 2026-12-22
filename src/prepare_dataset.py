"""
Splits the raw Kaggle dataset into dataset/train/<label> and
dataset/val/<label> folders, according to config.CLASS_MAP.

Usage:
    python src/prepare_dataset.py
"""

import random
import shutil
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def print_available_folders() -> None:
    print("Exact folders found in IMG_CLASSES:")
    for folder in sorted(config.IMG_CLASSES_DIR.iterdir()):
        if folder.is_dir():
            print(f"  '{folder.name}'")


def create_output_dirs() -> None:
    for split_dir in (config.TRAIN_DIR, config.VAL_DIR):
        for label in set(config.CLASS_MAP.values()):
            (split_dir / label).mkdir(parents=True, exist_ok=True)
    print("✅ Folders created:", sorted(set(config.CLASS_MAP.values())))


def split_and_copy() -> None:
    random.seed(config.RANDOM_SEED)

    for folder_name, label in config.CLASS_MAP.items():
        src = config.IMG_CLASSES_DIR / folder_name
        if not src.exists():
            print(f"❌ Not found: {folder_name}")
            continue

        images = [f for f in src.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
        random.shuffle(images)

        split_idx = int(len(images) * (1 - config.VAL_SPLIT))
        train_imgs = images[:split_idx]
        val_imgs = images[split_idx:]

        for img in train_imgs:
            shutil.copy(img, config.TRAIN_DIR / label / img.name)
        for img in val_imgs:
            shutil.copy(img, config.VAL_DIR / label / img.name)

        print(f"✅ {label}: {len(train_imgs)} train, {len(val_imgs)} val  (source: '{folder_name}')")


if __name__ == "__main__":
    if not config.IMG_CLASSES_DIR.exists():
        raise SystemExit(
            f"❌ {config.IMG_CLASSES_DIR} not found. Run src/download_data.py first."
        )

    print_available_folders()
    print()
    create_output_dirs()
    split_and_copy()
