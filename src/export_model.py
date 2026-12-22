"""
Loads the best trained checkpoint and exports it as TorchScript, which is
the format DJL (Deep Java Library) reads for inference.

Usage:
    python src/export_model.py
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


def build_model_for_inference() -> nn.Module:
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, config.NUM_CLASSES)
    return model


def export() -> None:
    if not config.BEST_MODEL_PATH.exists():
        raise SystemExit(
            f"❌ {config.BEST_MODEL_PATH} not found. Run src/train.py first "
            f"(or check checkpoints/last_epoch.pth if training was interrupted)."
        )

    config.EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    model = build_model_for_inference()
    model.load_state_dict(torch.load(config.BEST_MODEL_PATH, map_location=device))
    model.eval()

    example = torch.rand(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    traced = torch.jit.trace(model, example)
    traced.save(str(config.TORCHSCRIPT_MODEL_PATH))

    size_mb = config.TORCHSCRIPT_MODEL_PATH.stat().st_size / 1024 / 1024
    print(f"✅ Exported as {config.TORCHSCRIPT_MODEL_PATH}")
    print(f"File size: {size_mb:.1f} MB")


if __name__ == "__main__":
    export()
