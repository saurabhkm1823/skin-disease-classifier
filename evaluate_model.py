# evaluate_model.py
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, precision_score,
                             recall_score, f1_score)
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ── Config ──
CLASS_NAMES  = ['acne', 'eczema', 'normal', 'ringworm']
MODEL_PATH = 'checkpoints/best_model.pth' # adjust if needed
VAL_DIR      = 'dataset/val'
DEVICE       = torch.device('cpu')

# ── Load validation data ──
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_dataset = datasets.ImageFolder(VAL_DIR, transform=val_transform)
val_loader  = torch.utils.data.DataLoader(
    val_dataset, batch_size=32, shuffle=False, num_workers=0
)


print(f"✅ Validation images: {len(val_dataset)}")
print(f"   Classes detected: {val_dataset.classes}")

# ── Load model ──
model = models.efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 4)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print(f"✅ Model loaded from {MODEL_PATH}")

# ── Run inference ──
all_preds  = []
all_labels = []
all_probs  = []

with torch.no_grad():
    for images, labels in val_loader:
        outputs = model(images)
        probs   = torch.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)

# ── Metrics ──
print("\n" + "="*60)
print("         EVALUATION RESULTS — EfficientNet-B0")
print("="*60)

acc       = accuracy_score(all_labels, all_preds) * 100
precision = precision_score(all_labels, all_preds, average='weighted') * 100
recall    = recall_score(all_labels, all_preds, average='weighted') * 100
f1        = f1_score(all_labels, all_preds, average='weighted') * 100

print(f"\n  Overall Accuracy  : {acc:.2f}%")
print(f"  Weighted Precision: {precision:.2f}%")
print(f"  Weighted Recall   : {recall:.2f}%")
print(f"  Weighted F1-Score : {f1:.2f}%")

print("\n" + "-"*60)
print("  Per-Class Report")
print("-"*60)
print(classification_report(all_labels, all_preds,
                            target_names=CLASS_NAMES,
                            digits=4))

# ── Confusion Matrix ──
cm = confusion_matrix(all_labels, all_preds)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('EfficientNet-B0 — Skin Disease Classification\nEvaluation Results',
             fontsize=14, fontweight='bold', color='#1e3a8a')

# Plot 1 — Confusion matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            ax=axes[0], linewidths=0.5)
axes[0].set_title('Confusion Matrix', fontweight='bold')
axes[0].set_xlabel('Predicted Label')
axes[0].set_ylabel('True Label')

# Plot 2 — Per-class metrics bar chart
per_class_precision = precision_score(all_labels, all_preds,
                                      average=None) * 100
per_class_recall    = recall_score(all_labels, all_preds,
                                   average=None) * 100
per_class_f1        = f1_score(all_labels, all_preds,
                               average=None) * 100

x     = np.arange(len(CLASS_NAMES))
width = 0.25

bars1 = axes[1].bar(x - width, per_class_precision, width,
                    label='Precision', color='#2a78d6', alpha=0.85)
bars2 = axes[1].bar(x,          per_class_recall,    width,
                    label='Recall',    color='#1baf7a', alpha=0.85)
bars3 = axes[1].bar(x + width,  per_class_f1,        width,
                    label='F1-Score',  color='#eb6834', alpha=0.85)

axes[1].set_xlabel('Disease Class')
axes[1].set_ylabel('Score (%)')
axes[1].set_title('Per-Class Precision, Recall & F1-Score',
                  fontweight='bold')
axes[1].set_xticks(x)
axes[1].set_xticklabels(CLASS_NAMES)
axes[1].set_ylim(0, 110)
axes[1].legend()
axes[1].grid(axis='y', alpha=0.3)

# Add value labels on bars
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., h + 0.5,
                     f'{h:.1f}', ha='center', va='bottom',
                     fontsize=8, fontweight='bold')

plt.tight_layout()
plt.savefig('evaluation_results.png', dpi=150,
            bbox_inches='tight', facecolor='white')
print("\n✅ Chart saved as evaluation_results.png")
plt.show()

# ── Summary table ──
print("\n" + "="*60)
print("  Per-Class Summary Table")
print("="*60)
print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
print(f"  {'-'*44}")
for i, cls in enumerate(CLASS_NAMES):
    print(f"  {cls:<12} {per_class_precision[i]:>9.2f}% "
          f"{per_class_recall[i]:>9.2f}% "
          f"{per_class_f1[i]:>9.2f}%")
print(f"  {'-'*44}")
print(f"  {'Weighted':<12} {precision:>9.2f}% "
      f"{recall:>9.2f}% {f1:>9.2f}%")
print("="*60)