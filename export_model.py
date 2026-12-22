import torch
import torch.nn as nn
from torchvision import models
import os

print("="*50)
print("   Exporting model to TorchScript (.pt)")
print("="*50)

# Load model architecture
model = models.efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(
    model.classifier[1].in_features, 4
)

# Load your trained weights
MODEL_PATH = 'checkpoints/best_model.pth'
if not os.path.exists(MODEL_PATH):
    print(f"❌ Not found: {MODEL_PATH}")
    exit()

model.load_state_dict(
    torch.load(MODEL_PATH, map_location='cpu')
)
model.eval()
print(f"✅ Loaded weights from {MODEL_PATH}")

# Export as TorchScript
example = torch.rand(1, 3, 224, 224)
traced  = torch.jit.trace(model, example)
traced.save('disease_model.pt')

size = os.path.getsize('disease_model.pt') / 1024 / 1024
print(f"✅ Exported: disease_model.pt ({size:.1f} MB)")

# Copy to Spring Boot automatically
import shutil
spring_path = os.path.expanduser(
    '~/Downloads/disease-ai/src/main/resources/models/disease_model.pt'
)
os.makedirs(os.path.dirname(spring_path), exist_ok=True)

if os.path.exists(os.path.dirname(spring_path)):
    shutil.copy('disease_model.pt', spring_path)
    print(f"✅ Copied to Spring Boot: {spring_path}")
else:
    print(f"⚠️  Spring Boot folder not found")
    print(f"   Manually copy disease_model.pt to:")
    print(f"   disease-ai/src/main/resources/models/")

print("\n✅ Done! Restart Spring Boot to load the real model.")