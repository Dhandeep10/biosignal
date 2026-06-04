# quick_eval.py — Updated for Batch Processing
import numpy as np
from sklearn.metrics import classification_report
import torch
from model import ECGClassifier

X = np.load("data/processed2/X.npy").astype(np.float32)
y = np.load("data/processed2/y.npy")

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = ECGClassifier(num_classes=5).to(device)
model.load_state_dict(torch.load("models4/ecg_cnn_best.pth", map_location=device, weights_only=True))
model.eval()

# Batch settings
batch_size = 512
all_preds = []

print(f"Evaluating {len(X)} samples...")

with torch.no_grad():
    for i in range(0, len(X), batch_size):
        # Extract batch and add channel dimension
        batch_X = X[i : i + batch_size]
        X_tensor = torch.tensor(batch_X[:, np.newaxis, :]).to(device)
        
        # Get predictions
        outputs = model(X_tensor)
        batch_preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(batch_preds)

CLASS_NAMES = ["Normal", "APB", "PVC", "Fusion", "Paced"]
print(classification_report(y, all_preds, target_names=CLASS_NAMES))