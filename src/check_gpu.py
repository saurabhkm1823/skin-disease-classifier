"""
Quick sanity check: confirms PyTorch can see a GPU (NVIDIA CUDA or Apple
Silicon MPS) before you kick off a 50-epoch training run. Run this first.

Usage:
    python src/check_gpu.py
"""

import platform

import torch


def main() -> None:
    print(f"PyTorch version: {torch.__version__}")
    print(f"Platform: {platform.system()} {platform.machine()}")

    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        print(f"\n✅ {device_count} CUDA GPU(s) detected:")
        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            print(f"  [{i}] {props.name} — {props.total_memory / 1024**3:.1f} GB VRAM")
        print("\n✅ Ready to train on GPU (CUDA).")
        return

    if torch.backends.mps.is_available():
        print("\n✅ Apple Silicon GPU (MPS) detected.")
        print("✅ Ready to train on GPU (MPS).")
        return

    print(
        "\n❌ No GPU detected (no CUDA, no MPS). Likely causes:\n"
        "   1. On a MacBook: MPS needs macOS 12.3+ and torch>=2.0. Check with:\n"
        "      python -c \"import torch; print(torch.backends.mps.is_available(), "
        "torch.backends.mps.is_built())\"\n"
        "      If is_built() is False, your torch build doesn't include MPS — "
        "reinstall a recent torch: pip install --upgrade torch torchvision\n"
        "   2. On a PC/Linux with an NVIDIA GPU: you likely installed the "
        "CPU-only build of torch. Reinstall using the command for your CUDA "
        "version from https://pytorch.org/get-started/locally/\n"
        "      e.g. for CUDA 12.1:\n"
        "      pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121\n"
        "   3. No dedicated GPU on this machine at all — set REQUIRE_GPU = "
        "False in config.py to allow (slow) CPU training.\n"
    )


if __name__ == "__main__":
    main()
