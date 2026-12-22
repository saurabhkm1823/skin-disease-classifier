"""
Trains an EfficientNet-B0 classifier on the prepared train/val dataset.

GPU-enabled by default (raises an error if no CUDA GPU is found, since
config.EPOCHS is large — see config.REQUIRE_GPU to allow CPU fallback).
Uses automatic mixed precision (AMP) on GPU for faster training.

Saves:
  - checkpoints/best_model.pth   -> plain state_dict, best val accuracy so far
                                     (this is what export_model.py reads)
  - checkpoints/last_epoch.pth   -> full checkpoint (model/optimizer/scheduler/
                                     epoch/best_val_acc) so training can RESUME
                                     if interrupted (disconnect, crash, etc.)

Usage:
    python src/train.py
    python src/train.py --resume        # resume from checkpoints/last_epoch.pth
"""

import argparse
import os
import sys
from pathlib import Path

# Fix "SSL: CERTIFICATE_VERIFY_FAILED" when downloading pretrained weights
# on macOS (Python often can't find the system's trusted certificates).
# Must run before torch tries to download anything.
import certifi
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torchvision import datasets, models, transforms

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


def get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✅ Using GPU (CUDA): {torch.cuda.get_device_name(device)}")
        return device

    if torch.backends.mps.is_available():
        print("✅ Using GPU (Apple Silicon / MPS)")
        return torch.device("mps")

    if config.REQUIRE_GPU:
        raise SystemExit(
            "❌ No GPU found (no CUDA, no MPS), but config.REQUIRE_GPU = True.\n"
            "   - On Colab: Runtime -> Change runtime type -> GPU (T4 etc.)\n"
            "   - On Mac: MPS requires macOS 12.3+ and torch>=2.0 — check "
            "`python -c \"import torch; print(torch.backends.mps.is_available())\"`\n"
            "   - Locally with NVIDIA: make sure a CUDA-capable GPU + matching "
            "torch build is installed (see https://pytorch.org/get-started/locally/).\n"
            "   - Or set REQUIRE_GPU = False in config.py to allow slow CPU training."
        )

    print("⚠️  No GPU found — falling back to CPU (this will be slow for "
          f"{config.EPOCHS} epochs).")
    return torch.device("cpu")


def build_transforms():
    train_transform = transforms.Compose(
        [
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        ]
    )
    return train_transform, val_transform


def build_dataloaders(device: torch.device):
    train_transform, val_transform = build_transforms()

    train_dataset = datasets.ImageFolder(config.TRAIN_DIR, transform=train_transform)
    val_dataset = datasets.ImageFolder(config.VAL_DIR, transform=val_transform)

    pin_memory = device.type == "cuda"
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=pin_memory,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=pin_memory,
    )

    print("✅ Classes:", train_dataset.classes)
    return train_loader, val_loader


def build_model(device: torch.device) -> nn.Module:
    model = models.efficientnet_b0(weights="IMAGENET1K_V1")
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, config.NUM_CLASSES)
    return model.to(device)


def run_epoch_train(model, loader, criterion, optimizer, device, scaler, use_amp):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return 100.0 * correct / total


def run_epoch_val(model, loader, device, use_amp):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    outputs = model(images)
            else:
                outputs = model(images)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    return 100.0 * correct / total


def train(resume: bool = False) -> None:
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()
    use_amp = config.USE_AMP and device.type == "cuda"
    if use_amp:
        print("✅ Mixed precision (AMP) enabled")

    train_loader, val_loader = build_dataloaders(device)
    model = build_model(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = StepLR(optimizer, step_size=config.LR_STEP_SIZE, gamma=config.LR_GAMMA)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_epoch = 0
    best_val_acc = 0.0

    if resume and config.LAST_EPOCH_MODEL_PATH.exists():
        print(f"↻ Resuming from {config.LAST_EPOCH_MODEL_PATH}")
        checkpoint = torch.load(config.LAST_EPOCH_MODEL_PATH, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_acc = checkpoint["best_val_acc"]
        print(f"   Resuming at epoch {start_epoch + 1}, best_val_acc so far: {best_val_acc:.1f}%")
    elif resume:
        print(f"⚠️  --resume passed but {config.LAST_EPOCH_MODEL_PATH} not found — starting fresh.")

    if start_epoch >= config.EPOCHS:
        print(f"✅ Already completed {config.EPOCHS} epochs. Nothing to do.")
        return

    print(f"\n🚀 Starting training (epochs {start_epoch + 1}-{config.EPOCHS})...")
    for epoch in range(start_epoch, config.EPOCHS):
        train_acc = run_epoch_train(model, train_loader, criterion, optimizer, device, scaler, use_amp)
        val_acc = run_epoch_val(model, val_loader, device, use_amp)
        scheduler.step()

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            torch.save(model.state_dict(), config.BEST_MODEL_PATH)

        # Full checkpoint every epoch so a disconnect/crash can resume with --resume.
        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
            },
            config.LAST_EPOCH_MODEL_PATH,
        )

        marker = " 💾 saved!" if is_best else ""
        print(f"Epoch {epoch + 1:2d}/{config.EPOCHS} — Train: {train_acc:.1f}% | Val: {val_acc:.1f}%{marker}")

    print(f"\n✅ Done! Best accuracy: {best_val_acc:.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints/last_epoch.pth")
    args = parser.parse_args()

    if not config.TRAIN_DIR.exists() or not config.VAL_DIR.exists():
        raise SystemExit(
            f"❌ {config.TRAIN_DIR} / {config.VAL_DIR} not found. "
            "Run src/prepare_dataset.py first."
        )
    train(resume=args.resume)
