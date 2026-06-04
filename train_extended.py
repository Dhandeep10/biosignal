#!/usr/bin/env python3
"""
train_extended.py - Fast single-model training on extended dataset
Uses best practices from train5.py but trains a single model for speed.
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from collections import Counter
from model import ECGClassifier

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

CLASS_NAMES = ["Normal", "APB", "PVC", "Fusion", "Paced"]

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        n_classes = inputs.size(1)
        
        if self.label_smoothing > 0:
            with torch.no_grad():
                smooth_targets = torch.zeros_like(inputs)
                smooth_targets.fill_(self.label_smoothing / (n_classes - 1))
                smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
        
        log_probs = F.log_softmax(inputs, dim=1)
        probs = torch.exp(log_probs)
        
        if self.label_smoothing > 0:
            ce_loss = -(smooth_targets * log_probs).sum(dim=1)
            pt = (smooth_targets * probs).sum(dim=1)
        else:
            ce_loss = F.cross_entropy(inputs, targets, reduction='none')
            pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets)
            focal_loss = alpha_t * focal_loss
        
        return focal_loss.mean()


def augment_batch(x, y):
    """Simple augmentation"""
    batch_size = x.size(0)
    
    # Gaussian noise
    if np.random.rand() < 0.5:
        x = x + torch.randn_like(x) * 0.03
    
    # Amplitude scaling
    if np.random.rand() < 0.5:
        scale = 0.8 + torch.rand(batch_size, 1, 1, device=x.device) * 0.4
        x = x * scale
    
    return x


print("="*70)
print("BioSignal Extended Dataset Training")
print("="*70)

# Load data
print("\nLoading extended dataset...")
X = np.load("data/processed_extended/X.npy").astype(np.float32)
y = np.load("data/processed_extended/y.npy").astype(np.int64)
patients = np.load("data/processed_extended/patient_ids.npy")

print(f"Total: {len(X)} beats from {len(np.unique(patients))} patients")
print(f"Distribution: {dict(Counter(y))}")

# Patient-level split (80/20)
unique_patients = np.unique(patients)
train_pats, val_pats = train_test_split(unique_patients, test_size=0.2, random_state=42)

train_mask = np.isin(patients, train_pats)
val_mask = np.isin(patients, val_pats)

X_train_raw = X[train_mask]
y_train_raw = y[train_mask]
X_val = X[val_mask]
y_val = y[val_mask]

print(f"\nTrain: {len(X_train_raw)} beats from {len(train_pats)} patients")
print(f"Val: {len(X_val)} beats from {len(val_pats)} patients")

# Apply SMOTE
print("\nApplying SMOTE oversampling...")
counts = Counter(y_train_raw)
target_counts = {
    0: counts[0],
    1: max(counts[1], counts[0] // 8),
    2: counts[2],
    3: max(3000, counts[3] * 4),  # Boost Fusion significantly
    4: counts[4],
}

print(f"Original: {counts}")
print(f"Target: {target_counts}")

X_flat = X_train_raw.reshape(len(X_train_raw), -1)
smote = SMOTE(sampling_strategy=target_counts, k_neighbors=min(5, min(counts.values()) - 1), random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_flat, y_train_raw)
X_train = X_resampled.reshape(-1, 500).astype(np.float32)
y_train = y_resampled.astype(np.int64)

print(f"After SMOTE: {Counter(y_train)}")

# Add channel dimension
X_train = X_train[:, np.newaxis, :]
X_val = X_val[:, np.newaxis, :]

# Class weights
class_weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
weights_tensor[1] *= 2.0  # Boost APB
weights_tensor[3] *= 3.0  # Boost Fusion heavily
print(f"\nClass weights: {weights_tensor.cpu().numpy()}")

# Weighted sampler
sample_weights = np.array([weights_tensor[label].item() for label in y_train])
sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

# Dataloaders
train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))

train_dl = DataLoader(train_ds, batch_size=256, sampler=sampler, num_workers=0)
val_dl = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)

# Model
print("\nInitializing model...")
model = ECGClassifier(num_classes=5).to(DEVICE)
criterion = FocalLoss(alpha=weights_tensor, gamma=2.5, label_smoothing=0.05)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

# Training loop
print("\nTraining...")
print("="*70)
best_f1 = 0.0
patience_counter = 0
EPOCHS = 25
PATIENCE = 6

for epoch in range(EPOCHS):
    # Train
    model.train()
    total_loss = 0
    for xb, yb in train_dl:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        xb = augment_batch(xb, yb)
        
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    
    train_loss = total_loss / len(train_dl)
    
    # Evaluate
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in val_dl:
            xb = xb.to(DEVICE)
            probs = torch.softmax(model(xb), dim=1)
            preds = torch.argmax(probs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(yb.numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    accuracy = (all_preds == all_labels).mean()
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    
    # Per-class recalls
    recalls = {}
    for i, name in enumerate(CLASS_NAMES):
        mask = all_labels == i
        if mask.sum() > 0:
            recalls[name] = (all_preds[mask] == i).mean()
        else:
            recalls[name] = 0.0
    
    scheduler.step()
    
    print(f"Epoch {epoch+1:02d}/{EPOCHS}  loss={train_loss:.4f}  acc={accuracy:.4f}  f1={macro_f1:.4f}  "
          f"Fusion={recalls['Fusion']:.2f}  APB={recalls['APB']:.2f}")
    
    if macro_f1 > best_f1:
        best_f1 = macro_f1
        patience_counter = 0
        torch.save(model.state_dict(), "models6/ecg_cnn_extended.pth")
        print(f"  ✓ Saved (best F1={macro_f1:.4f})")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"  → Early stopping")
            break

# Final evaluation
print("\n" + "="*70)
print("FINAL EVALUATION")
print("="*70)

model.load_state_dict(torch.load("models6/ecg_cnn_extended.pth", weights_only=True))
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for xb, yb in val_dl:
        xb = xb.to(DEVICE)
        probs = torch.softmax(model(xb), dim=1)
        preds = torch.argmax(probs, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(yb.numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES, zero_division=0))

print("\nConfusion Matrix:")
cm = confusion_matrix(all_labels, all_preds)
print(f"{'':8s}", end="")
for name in CLASS_NAMES:
    print(f"{name:>8s}", end="")
print()
for i, name in enumerate(CLASS_NAMES):
    print(f"{name:8s}", end="")
    for j in range(len(CLASS_NAMES)):
        print(f"{cm[i,j]:8d}", end="")
    print()

print(f"\n✅ Model saved to models6/ecg_cnn_extended.pth")
print(f"   Overall Accuracy: {(all_preds == all_labels).mean():.4f}")
print(f"   Macro F1: {f1_score(all_labels, all_preds, average='macro', zero_division=0):.4f}")
