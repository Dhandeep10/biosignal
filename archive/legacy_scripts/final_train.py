# final_train.py — trains on ALL data for deployment
import os
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.utils.class_weight import compute_class_weight
from model import ECGClassifier

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Training final model on ALL data: {DEVICE}")

X = np.load("data/processed/X.npy").astype(np.float32)
y = np.load("data/processed/y.npy").astype(np.int64)

print(f"Total beats: {len(X)}")

X_all = X[:, np.newaxis, :]

class_weights  = compute_class_weight("balanced", classes=np.unique(y), y=y)
weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

ds = TensorDataset(torch.from_numpy(X_all), torch.from_numpy(y))
dl = DataLoader(ds, batch_size=256, shuffle=True, num_workers=0)

model     = ECGClassifier(num_classes=5).to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=weights_tensor)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=5e-4,          # lower than before — more stable
    steps_per_epoch=len(dl),
    epochs=20,
    pct_start=0.4,        # longer warmup
    anneal_strategy='cos'
)

EPOCHS = 20
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for xb, yb in dl:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1:02d}/{EPOCHS}  loss={total_loss/len(dl):.4f}")

os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/ecg_cnn.pth")
print("\nFinal model saved to models/ecg_cnn.pth")
print("Run evaluate.py against the chosen data/model dirs to report validated metrics.")