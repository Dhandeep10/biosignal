# train.py
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import StratifiedKFold
from model import ECGClassifier

# Enable MPS fallback for unsupported ops
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Training on: {DEVICE}")

# ── Focal Loss Implementation ─────────────────────────────────────────────────
class FocalLoss(nn.Module):
    # STABLE: Gamma remains 2.0
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# ── Stage 3 Augmentation ─────────────────────────────────────────────────────
def augment(x, y):
    # 1. Base stable augmentation
    if np.random.rand() < 0.5:
        x = x + torch.randn_like(x) * 0.02
    if np.random.rand() < 0.5:
        x = x * (0.85 + torch.rand(1).item() * 0.3)
    if np.random.rand() < 0.3:
        t = torch.linspace(0, 1, x.shape[-1], device=x.device)
        wander = 0.05 * torch.sin(2 * np.pi * torch.rand(1).item() * t)
        x = x + wander.unsqueeze(0).unsqueeze(0)
    if np.random.rand() < 0.4:
        shift = np.random.randint(-20, 20)
        x = torch.roll(x, shift, dims=-1)
        
    # 2. Stage 3 Targeted MILD Noise (Fusion Only)
    # Prevents memorization of the 800 Fusion beats without destroying morphology
    fusion_mask = (y == 3).view(-1, 1, 1)
    if fusion_mask.any():
        x = torch.where(
            fusion_mask,
            x + torch.randn_like(x) * 0.03,
            x
        )
        
    return x

# ── Helpers ───────────────────────────────────────────────────────────────────
def run_train(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        
        # Pass labels to trigger targeted Fusion noise
        xb = augment(xb, yb) 
        
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def run_eval(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            preds = model(xb).argmax(dim=1)
            correct += (preds == yb).sum().item()
            total   += yb.size(0)
    return correct / total

# ── Load data ─────────────────────────────────────────────────────────────────
X        = np.load("data/processed2/X.npy").astype(np.float32)
y        = np.load("data/processed2/y.npy").astype(np.int64)
patients = np.load("data/processed2/patient_ids.npy")

unique_patients = np.unique(patients)
print(f"Total patients: {len(unique_patients)}, Total beats: {len(X)}")
print(f"Signal length: {X.shape[1]} samples")

# ── Stratified patient split by morphology ────────────────────────────────────
patient_dominant_class = []
for pid in unique_patients:
    mask   = patients == pid
    labels = y[mask]
    dominant = 0 if (labels == 0).mean() > 0.80 else 1
    patient_dominant_class.append(dominant)

patient_dominant_class = np.array(patient_dominant_class)

# ── K-Fold Training ───────────────────────────────────────────────────────────
N_FOLDS  = 5
EPOCHS   = 30
PATIENCE = 10

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
fold_best_accs = []

for fold, (train_idx, val_idx) in enumerate(skf.split(unique_patients, patient_dominant_class)):
    train_patients = unique_patients[train_idx]
    val_patients   = unique_patients[val_idx]

    train_mask = np.isin(patients, train_patients)
    val_mask   = np.isin(patients, val_patients)

    X_train = X[train_mask][:, np.newaxis, :]
    y_train = y[train_mask]
    X_val   = X[val_mask][:,   np.newaxis, :]
    y_val   = y[val_mask]

    print(f"\n{'='*57}")
    print(f"FOLD {fold+1}/{N_FOLDS} | Train: {len(X_train)} beats | Val: {len(X_val)} beats")

    # 1. Base Class Weights
    class_weights  = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    
    # 2. Stage 3 Slight Rebalancing (Gentle nudge for boundary separation)
    # y=1 is APB, y=3 is Fusion
    weights_tensor[1] *= 1.3
    weights_tensor[3] *= 1.5

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds   = TensorDataset(torch.from_numpy(X_val),   torch.from_numpy(y_val))
    
    train_dl = DataLoader(train_ds, batch_size=256, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=256, shuffle=False, num_workers=0)

    model = ECGClassifier(num_classes=5).to(DEVICE)
    
    # Using the adjusted weights tensor with stable gamma=2.0
    criterion = FocalLoss(alpha=weights_tensor, gamma=2.0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_val_acc     = 0.0
    patience_counter = 0

    for epoch in range(EPOCHS):
        train_loss = run_train(model, train_dl, criterion, optimizer)
        train_acc  = run_eval(model, train_dl)
        val_acc    = run_eval(model, val_dl)

        scheduler.step()

        gap = train_acc - val_acc
        print(f"  Epoch {epoch+1:02d}/{EPOCHS}  loss={train_loss:.4f}  "
              f"train_acc={train_acc:.4f}  val_acc={val_acc:.4f}  gap={gap:+.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), f"models4/ecg_cnn_fold{fold+1}.pth")
            print(f"    -> Saved best (acc={val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"    -> Early stopping at epoch {epoch+1}")
                break

    fold_best_accs.append(best_val_acc)
    print(f"  Fold {fold+1} best val_acc: {best_val_acc:.4f}")

print(f"\n{'='*57}")
print(f"K-FOLD RESULTS:")
for i, acc in enumerate(fold_best_accs):
    print(f"  Fold {i+1}: {acc:.4f}")
print(f"  Mean: {np.mean(fold_best_accs):.4f} ± {np.std(fold_best_accs):.4f}")