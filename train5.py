# train5.py — A+ Training Pipeline with SMOTE + Ensemble + Advanced Augmentation
#
# Key improvements over train4.py:
#   1. SMOTE oversampling for Fusion (802→4000) and APB (2545→5000)
#   2. Mixup augmentation for minority classes
#   3. More aggressive class weights
#   4. Saves ALL fold models + creates ensemble weights
#   5. Better early stopping with patience on macro F1 (not just accuracy)

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from imblearn.over_sampling import SMOTE
from collections import Counter
from model import ECGClassifier

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Training on: {DEVICE}")

CLASS_NAMES = ["Normal", "APB", "PVC", "Fusion", "Paced"]

# ── Focal Loss with Label Smoothing ──────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.1, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(self, inputs, targets):
        n_classes = inputs.size(1)
        
        # Label smoothing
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
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


# ── Advanced Augmentation with Mixup ─────────────────────────────────────────
def augment_batch(x, y, mixup_alpha=0.2):
    batch_size = x.size(0)
    
    # Standard augmentations
    # 1. Gaussian noise
    if np.random.rand() < 0.5:
        x = x + torch.randn_like(x) * 0.03
    
    # 2. Amplitude scaling
    if np.random.rand() < 0.5:
        scale = 0.8 + torch.rand(batch_size, 1, 1, device=x.device) * 0.4
        x = x * scale
    
    # 3. Baseline wander
    if np.random.rand() < 0.4:
        t = torch.linspace(0, 1, x.shape[-1], device=x.device)
        freq = torch.rand(batch_size, 1, device=x.device) * 0.5
        phase = torch.rand(batch_size, 1, device=x.device) * 2 * np.pi
        wander = 0.08 * torch.sin(2 * np.pi * freq * t.unsqueeze(0) + phase)
        x = x + wander.unsqueeze(1)
    
    # 4. Time shift
    if np.random.rand() < 0.4:
        shifts = np.random.randint(-30, 30, size=batch_size)
        for i, shift in enumerate(shifts):
            x[i] = torch.roll(x[i], int(shift), dims=-1)
    
    # 5. Targeted noise for minority classes (APB=1, Fusion=3)
    minority_mask = ((y == 1) | (y == 3)).view(-1, 1, 1)
    if minority_mask.any():
        x = torch.where(minority_mask, x + torch.randn_like(x) * 0.04, x)
    
    # 6. Mixup for minority classes
    if mixup_alpha > 0 and np.random.rand() < 0.3:
        minority_indices = ((y == 1) | (y == 3)).nonzero(as_tuple=True)[0]
        if len(minority_indices) > 1:
            lam = np.random.beta(mixup_alpha, mixup_alpha)
            perm = minority_indices[torch.randperm(len(minority_indices))]
            for i, j in zip(minority_indices[:len(perm)], perm):
                x[i] = lam * x[i] + (1 - lam) * x[j]
    
    return x


# ── Training and Evaluation ──────────────────────────────────────────────────
def run_train(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        xb = augment_batch(xb, yb)
        
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def run_eval(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            preds = model(xb).argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(yb.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    accuracy = (all_preds == all_labels).mean()
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    
    # Per-class recall
    recalls = {}
    for i, name in enumerate(CLASS_NAMES):
        mask = all_labels == i
        if mask.sum() > 0:
            recalls[name] = (all_preds[mask] == i).mean()
        else:
            recalls[name] = 0.0
    
    return accuracy, macro_f1, recalls


# ── SMOTE Oversampling ───────────────────────────────────────────────────────
def apply_smote(X_train, y_train, target_counts=None):
    """Apply SMOTE to oversample minority classes."""
    if target_counts is None:
        # Default: bring minority classes up to reasonable levels
        counts = Counter(y_train)
        normal_count = counts[0]
        target_counts = {
            0: normal_count,           # Keep Normal as-is
            1: min(8000, normal_count // 10),   # APB: up to 8000
            2: counts[2],              # Keep PVC as-is
            3: min(5000, normal_count // 15),   # Fusion: up to 5000
            4: counts[4],              # Keep Paced as-is
        }
    
    print(f"  Original class distribution: {Counter(y_train)}")
    print(f"  Target distribution: {target_counts}")
    
    # Flatten X for SMOTE (expects 2D)
    X_flat = X_train.reshape(len(X_train), -1)
    
    smote = SMOTE(
        sampling_strategy=target_counts,
        k_neighbors=min(5, min(Counter(y_train).values()) - 1),
        random_state=42
    )
    
    X_resampled, y_resampled = smote.fit_resample(X_flat, y_train)
    X_resampled = X_resampled.reshape(-1, X_train.shape[1])
    
    print(f"  After SMOTE: {Counter(y_resampled)}")
    
    return X_resampled.astype(np.float32), y_resampled.astype(np.int64)


# ── Load Data ────────────────────────────────────────────────────────────────
print("Loading data...")
X = np.load("data/processed2/X.npy").astype(np.float32)
y = np.load("data/processed2/y.npy").astype(np.int64)
patients = np.load("data/processed2/patient_ids.npy")

unique_patients = np.unique(patients)
print(f"Total patients: {len(unique_patients)}, Total beats: {len(X)}")
print(f"Class distribution: {Counter(y)}")

# Patient-level stratification
patient_dominant_class = []
for pid in unique_patients:
    mask = patients == pid
    labels = y[mask]
    dominant = 0 if (labels == 0).mean() > 0.80 else 1
    patient_dominant_class.append(dominant)
patient_dominant_class = np.array(patient_dominant_class)

# ── K-Fold Training ──────────────────────────────────────────────────────────
N_FOLDS = 3  # Reduced from 5 for faster training
EPOCHS = 30  # Reduced from 40
PATIENCE = 8  # Reduced from 12

os.makedirs("models6", exist_ok=True)

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
fold_results = []

for fold, (train_idx, val_idx) in enumerate(skf.split(unique_patients, patient_dominant_class)):
    print(f"\n{'='*65}")
    print(f"FOLD {fold+1}/{N_FOLDS}")
    print(f"{'='*65}")
    
    train_patients = unique_patients[train_idx]
    val_patients = unique_patients[val_idx]

    train_mask = np.isin(patients, train_patients)
    val_mask = np.isin(patients, val_patients)

    X_train_raw = X[train_mask]
    y_train_raw = y[train_mask]
    X_val = X[val_mask][:, np.newaxis, :]
    y_val = y[val_mask]

    print(f"  Train: {len(X_train_raw)} beats from {len(train_patients)} patients")
    print(f"  Val: {len(X_val)} beats from {len(val_patients)} patients")

    # Apply SMOTE to training data
    print("\n  Applying SMOTE oversampling...")
    X_train_smote, y_train_smote = apply_smote(X_train_raw, y_train_raw)
    X_train = X_train_smote[:, np.newaxis, :]

    # Compute class weights (still needed even after SMOTE)
    class_weights = compute_class_weight("balanced", classes=np.unique(y_train_smote), y=y_train_smote)
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    
    # Additional boost for historically problematic classes
    weights_tensor[1] *= 2.0  # APB
    weights_tensor[3] *= 3.0  # Fusion
    print(f"  Class weights: {weights_tensor.cpu().numpy()}")

    # Create weighted sampler for balanced batches
    sample_weights = np.array([weights_tensor[label].item() for label in y_train_smote])
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train_smote))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    
    train_dl = DataLoader(train_ds, batch_size=256, sampler=sampler, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)

    # Initialize model
    model = ECGClassifier(num_classes=5).to(DEVICE)
    
    criterion = FocalLoss(alpha=weights_tensor, gamma=2.5, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

    best_macro_f1 = 0.0
    best_fusion_recall = 0.0
    patience_counter = 0

    for epoch in range(EPOCHS):
        train_loss = run_train(model, train_dl, criterion, optimizer)
        train_acc, train_f1, train_recalls = run_eval(model, train_dl)
        val_acc, val_f1, val_recalls = run_eval(model, val_dl)
        
        scheduler.step()
        
        # Track Fusion and APB specifically
        fusion_recall = val_recalls.get('Fusion', 0)
        apb_recall = val_recalls.get('APB', 0)
        
        print(f"  Epoch {epoch+1:02d}/{EPOCHS}  loss={train_loss:.4f}  "
              f"val_acc={val_acc:.4f}  val_f1={val_f1:.4f}  "
              f"Fusion={fusion_recall:.2f}  APB={apb_recall:.2f}")

        # Save based on macro F1 (balances all classes)
        # But also require some Fusion recall to prevent complete failure
        composite_score = val_f1 + 0.3 * fusion_recall + 0.2 * apb_recall
        
        if composite_score > best_macro_f1 + 0.3 * best_fusion_recall:
            best_macro_f1 = val_f1
            best_fusion_recall = fusion_recall
            patience_counter = 0
            torch.save(model.state_dict(), f"models6/ecg_cnn_fold{fold+1}.pth")
            print(f"    -> Saved (f1={val_f1:.4f}, Fusion={fusion_recall:.2f})")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"    -> Early stopping at epoch {epoch+1}")
                break

    fold_results.append({
        'fold': fold + 1,
        'best_f1': best_macro_f1,
        'best_fusion_recall': best_fusion_recall,
    })
    
    print(f"\n  Fold {fold+1} best: F1={best_macro_f1:.4f}, Fusion Recall={best_fusion_recall:.2f}")

# ── Summary ──────────────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print("K-FOLD RESULTS SUMMARY")
print(f"{'='*65}")
for r in fold_results:
    print(f"  Fold {r['fold']}: F1={r['best_f1']:.4f}, Fusion Recall={r['best_fusion_recall']:.2f}")

mean_f1 = np.mean([r['best_f1'] for r in fold_results])
mean_fusion = np.mean([r['best_fusion_recall'] for r in fold_results])
print(f"\n  Mean F1: {mean_f1:.4f}")
print(f"  Mean Fusion Recall: {mean_fusion:.2f}")

# Create ensemble marker file
with open("models5/ensemble_info.txt", "w") as f:
    f.write(f"Ensemble of {N_FOLDS} fold models\n")
    f.write(f"Training completed with SMOTE + advanced augmentation\n")
    f.write(f"Mean macro F1: {mean_f1:.4f}\n")
    f.write(f"Mean Fusion recall: {mean_fusion:.2f}\n")

print(f"\n✅ Training complete. Models saved to models5/")
print(f"   Use ensemble inference for best results.")


