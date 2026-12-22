# Skin Disease Classifier

EfficientNet-B0 transfer-learning pipeline that classifies skin images into
4 classes (`acne`, `eczema`, `normal`, `ringworm`), trained on the Kaggle
"Skin Diseases Image Dataset", exported to TorchScript for DJL (Deep Java
Library) inference.

Converted from a set of Google Colab notebook cells into a normal
VS Code / local project.

## Project layout

```
skin-disease-classifier/
├── .env.example          # copy to .env and fill in your Kaggle creds
├── .gitignore
├── .vscode/
│   ├── launch.json       # ready-made Run/Debug entries for each stage
│   └── settings.json     # points VS Code at the .venv interpreter
├── requirements.txt
├── config.py              # all paths / hyperparameters in one place
├── src/
│   ├── check_gpu.py       # verifies CUDA GPU is visible before training
│   ├── download_data.py   # downloads + unzips the Kaggle dataset
│   ├── prepare_dataset.py # splits raw dataset into train/val folders
│   ├── train.py           # trains EfficientNet-B0, saves best_model.pth
│   └── export_model.py    # exports best_model.pth -> disease_model.pt (TorchScript)
└── run_pipeline.py        # convenience script to run all steps in order
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

**GPU setup depends on your machine:**

**On a MacBook (Apple Silicon — M1/M2/M3/M4):**
PyTorch uses Apple's **MPS** backend instead of CUDA. A normal install
already includes MPS support, nothing special to configure:
```bash
pip install -r requirements.txt
```
MPS needs macOS 12.3+ and torch 2.0+ (the pinned version in
`requirements.txt` satisfies this).

**On Windows/Linux with an NVIDIA GPU:**
Plain `pip install torch` often installs the CPU-only build, which will
silently ignore your GPU. Install the CUDA-matched build first:
1. Run `nvidia-smi` in a terminal, note the "CUDA Version" shown top-right.
2. Get the matching install command from
   **https://pytorch.org/get-started/locally/**, e.g.:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   ```
3. Then: `pip install -r requirements.txt`

**Verify the GPU is actually visible** before running a 50-epoch job:
```bash
python src/check_gpu.py
```
This must print `✅ Ready to train on GPU (...)`. If it doesn't, fix that
first — `train.py` will refuse to run 50 epochs on plain CPU by default
(see `config.REQUIRE_GPU`).

Copy `.env.example` to `.env` and fill in your **own, freshly rotated**
Kaggle API credentials (Kaggle → Settings → API → Create New Token):

```
KAGGLE_USERNAME=your_username
KAGGLE_KEY=your_key
```

> ⚠️ The key that was in your original notebook cell was pasted in plaintext
> in a shared snippet. Treat it as burned — generate a new one from your
> Kaggle account before using this project, and never commit `.env` to git
> (it's already in `.gitignore`).

## Running it in VS Code

Open the project folder in VS Code, install the **Python** and **Python
Debugger** extensions if you don't have them, and select the `.venv`
interpreter (bottom-right corner, or `Ctrl+Shift+P` → "Python: Select
Interpreter").

The `.vscode/launch.json` included here gives you ready-made entries in the
**Run and Debug** panel (`Ctrl+Shift+D`) — just pick one from the dropdown
and hit ▶️, in order:

1. **Check GPU** — confirms CUDA is visible
2. **Download dataset**
3. **Prepare dataset**
4. **Train (50 epochs, GPU)**
5. **Export TorchScript**

There's also a **"Train (resume)"** entry and a **"Run full pipeline"**
entry that chains everything.

## Usage (command line, instead of VS Code's Run panel)

Run each stage individually:

```bash
python src/check_gpu.py
python src/download_data.py
python src/prepare_dataset.py
python src/train.py
python src/export_model.py
```

Or run the whole pipeline in one go:

```bash
python run_pipeline.py
```

### Training: GPU + 50 epochs

- `config.EPOCHS = 50`. `config.REQUIRE_GPU` controls whether a GPU is
  mandatory:
  - `True` (default) → `train.py` stops immediately with instructions if no
    GPU (CUDA or MPS) is found, instead of silently running 50 epochs on
    plain CPU (which can take hours/days).
  - `False` → allowed to fall back to CPU automatically; you'll just see a
    ⚠️ warning and it'll proceed (slowly).
- `train.py` auto-detects the best available device: **CUDA** (NVIDIA) →
  **MPS** (Apple Silicon) → CPU, in that order.
- Mixed precision (`config.USE_AMP = True`) only kicks in on **CUDA** —
  MPS doesn't support the same autocast/GradScaler path reliably, so it's
  skipped automatically there (training still runs on the GPU, just without
  the fp16 speedup).
- Every epoch now writes a **full checkpoint** (model + optimizer +
  scheduler + epoch number) to `checkpoints/last_epoch.pth`. If a 50-epoch
  run gets interrupted (Colab disconnect, crash, etc.), resume exactly where
  it left off instead of starting over:

  ```bash
  python src/train.py --resume
  ```

  `checkpoints/best_model.pth` is still the plain best-accuracy weights file
  that `export_model.py` reads, unaffected by resume.

## Notes / things worth revisiting

- **Class mapping looks mislabeled.** In the original notebook, the Kaggle
  folders were mapped like this:
  - `Psoriasis / Lichen Planus` → labeled `"acne"`
  - `Melanocytic Nevi (moles)` → labeled `"normal"`

  Neither of those folders is actually acne or "normal skin" — psoriasis is
  not acne, and melanocytic nevi are moles, not a lack of disease. This will
  silently train a model that reports wrong disease names at inference time.
  Double check `config.py`'s `CLASS_MAP` and point it at folders that
  actually match your 4 target labels before training for real use.
- **Training previously stopped at epoch 3/10** in your Colab session
  (likely a runtime disconnect), so `train.py` now saves checkpoints after
  *every* epoch (not just improvements) to `checkpoints/last_epoch.pth`, in
  addition to `best_model.pth`, so a crash doesn't lose all progress.
- GPU is used automatically if available (`torch.cuda.is_available()`),
  otherwise falls back to CPU.
