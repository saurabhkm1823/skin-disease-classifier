"""
Downloads and unzips the Kaggle skin diseases dataset.

Requires KAGGLE_USERNAME and KAGGLE_KEY to be set, either via a .env file
in the project root (loaded automatically) or already exported in your shell.

Usage:
    python src/download_data.py
"""

import os
import subprocess
import sys
import zipfile
from pathlib import Path

from dotenv import load_dotenv

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


def load_kaggle_credentials() -> None:
    load_dotenv(config.PROJECT_ROOT / ".env")

    username = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")

    if not username or not key:
        raise RuntimeError(
            "KAGGLE_USERNAME / KAGGLE_KEY not set. Copy .env.example to .env "
            "and fill in your credentials, or export them in your shell."
        )


def download_dataset() -> None:
    if config.IMG_CLASSES_DIR.exists():
        print(f"✅ Dataset already present at {config.IMG_CLASSES_DIR}, skipping download.")
        return

    print(f"⬇️  Downloading '{config.KAGGLE_DATASET_SLUG}' from Kaggle...")
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", config.KAGGLE_DATASET_SLUG],
        cwd=config.PROJECT_ROOT,
        check=True,
    )

    print(f"📦 Unzipping to {config.RAW_DATA_DIR} ...")
    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(config.RAW_ZIP_PATH, "r") as zf:
        zf.extractall(config.RAW_DATA_DIR)

    print("✅ Done!")


def print_structure(max_depth: int = 1) -> None:
    print("\nDataset structure:")
    for root, dirs, _files in os.walk(config.RAW_DATA_DIR):
        rel = Path(root).relative_to(config.RAW_DATA_DIR)
        depth = len(rel.parts)
        if depth <= max_depth:
            indent = "  " * depth
            print(f"{indent}{Path(root).name}/")


if __name__ == "__main__":
    load_kaggle_credentials()
    download_dataset()
    print_structure()
