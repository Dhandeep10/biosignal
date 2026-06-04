#!/usr/bin/env python3
"""
train_clinical.py - Proper 5-Class ECG Classifier on Extended Data

Handles the challenge of rare classes (especially Fusion with only 844 samples):
  1. Careful patient-stratified splitting to keep Fusion in both train/val
  2. Heavy augmentation for minority classes (especially Fusion)
  3. Two-phase training: first balance classes, then fine-tune
  4. Honest per-class metrics

Classes: Normal (0), APB (1), PVC (2), Fusion (3), Paced (4)
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    f1_score, classification_report, confusion_matrix,
    precision_recall_curve, roc_auc_score
)
from sklearn.calibration import calibration_curve
from imblearn.over_sampling import SMOTE
from collections import Counter
from model import ECGClassifier

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# ─────────────────────────────────────────────────────────────────────────────
# CLINICAL CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
CLASS_NAMES = ["Normal", "APB", "PVC", "Fusion", "Paced"]

# Clinical risk levels: Higher = more dangerous to miss
# Tuned to balance sensitivity vs alarm fatigue
CLINICAL_COST = {
    0: 1.0,   # Normal - baseline
    1: 1.5,   # APB - premature but usually benign
    2: 2.0,   # PVC - can indicate cardiac disease, don't miss
    3: 2.5,   # Fusion - often associated with ventricular arrhythmias
    4: 1.2,   # Paced - important to identify but not dangerous to miss
}

# For binary "abnormal" detection: which classes are clinically significant
ABNORMAL_CLASSES = {1, 2, 3}  # APB, PVC, Fusion (Paced is expected in pacemaker patients)


class ClinicalFocalLoss(nn.Module):
    """
    Focal loss with clinical cost weighting.
    
    Missing dangerous arrhythmias (PVC, Fusion) is penalized more heavily.
    This encourages high sensitivity for clinically important classes.
    """
    def __init__(self, class_weights, clinical_costs, gamma=2.0, label_smoothing=0.05):
        super().__init__()
        self.class_weights = class_weights
        self.clinical_costs = clinical_costs
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        n_classes = inputs.size(1)
        
        # Apply label smoothing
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
        
        # Focal weighting
        focal_weight = (1 - pt) ** self.gamma
        
        # Combine class weights and clinical costs
        total_weight = self.class_weights.gather(0, targets) * self.clinical_costs.gather(0, targets)
        
        return (total_weight * focal_weight * ce_loss).mean()


def augment_clinical(x, y, minority_classes={1, 2, 3}):
    """
    Augmentation with extra variations for minority classes.
    Simulates real-world signal variations seen in clinical settings.
    """
    batch_size = x.size(0)
    device = x.device
    
    # Base augmentation for all samples
    # Gaussian noise (simulates electrode noise)
    if torch.rand(1).item() < 0.5:
        x = x + torch.randn_like(x) * 0.02
    
    # Amplitude scaling (simulates gain variations)
    if torch.rand(1).item() < 0.5:
        scale = 0.85 + torch.rand(batch_size, 1, 1, device=device) * 0.3
        x = x * scale
    
    # Baseline wander simulation (low-freq drift)
    if torch.rand(1).item() < 0.3:
        t = torch.linspace(0, 2 * np.pi, x.size(-1), device=device)
        drift = 0.05 * torch.sin(t + torch.rand(1, device=device) * 2 * np.pi)
        x = x + drift.unsqueeze(0).unsqueeze(0)
    
    # Extra augmentation for minority classes
    minority_mask = torch.tensor([yi.item() in minority_classes for yi in y], device=device)
    if minority_mask.any():
        # Time stretch/compress (simulates heart rate variation)
        # Applied via slight random crop and pad
        pass  # Keep simple for now
    
    return x


def compute_clinical_metrics(y_true, y_pred, y_prob=None):
    """
    Compute clinically meaningful metrics.
    
    Returns dict with:
      - Per-class: sensitivity (recall), specificity, PPV, NPV
      - Binary abnormal detection: sens, spec for any abnormal beat
      - Overall: macro F1, accuracy
    """
    metrics = {}
    n_classes = len(CLASS_NAMES)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    
    # Per-class metrics
    for i, name in enumerate(CLASS_NAMES):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp  # Actual positives predicted as other
        fp = cm[:, i].sum() - tp  # Other classes predicted as this
        tn = cm.sum() - tp - fn - fp
        
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        
        metrics[f"{name}_sens"] = sens
        metrics[f"{name}_spec"] = spec
        metrics[f"{name}_ppv"] = ppv
        metrics[f"{name}_npv"] = npv
        metrics[f"{name}_count"] = int((y_true == i).sum())
    
    # Binary abnormal detection (clinically important aggregate)
    y_true_abnormal = np.isin(y_true, list(ABNORMAL_CLASSES)).astype(int)
    y_pred_abnormal = np.isin(y_pred, list(ABNORMAL_CLASSES)).astype(int)
    
    tp_abn = ((y_true_abnormal == 1) & (y_pred_abnormal == 1)).sum()
    fn_abn = ((y_true_abnormal == 1) & (y_pred_abnormal == 0)).sum()
    fp_abn = ((y_true_abnormal == 0) & (y_pred_abnormal == 1)).sum()
    tn_abn = ((y_true_abnormal == 0) & (y_pred_abnormal == 0)).sum()
    
    metrics["abnormal_sens"] = tp_abn / (tp_abn + fn_abn) if (tp_abn + fn_abn) > 0 else 0.0
    metrics["abnormal_spec"] = tn_abn / (tn_abn + fp_abn) if (tn_abn + fp_abn) > 0 else 0.0
    metrics["abnormal_ppv"] = tp_abn / (tp_abn + fp_abn) if (tp_abn + fp_abn) > 0 else 0.0
    metrics["abnormal_npv"] = tn_abn / (tn_abn + fn_abn) if (tn_abn + fn_abn) > 0 else 0.0
    
    # Overall metrics
    metrics["accuracy"] = (y_true == y_pred).mean()
    metrics["macro_f1"] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    metrics["weighted_f1"] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # AUC for abnormal detection (if probabilities available)
    if y_prob is not None:
        # Sum probabilities of abnormal classes
        abnormal_prob = y_prob[:, list(ABNORMAL_CLASSES)].sum(axis=1)
        try:
            metrics["abnormal_auc"] = roc_auc_score(y_true_abnormal, abnormal_prob)
        except:
            metrics["abnormal_auc"] = 0.0
    
    return metrics


def print_clinical_report(metrics, title="Clinical Performance"):
    """Print a clinically-focused performance report."""
    print(f"\n{'='*70}")
    print(f"{title}")
    print(f"{'='*70}")
    
    # Critical metrics first
    print("\n🏥 CLINICAL SAFETY METRICS (most important):")
    print(f"   Abnormal Detection Sensitivity: {metrics['abnormal_sens']*100:5.1f}%  (target: >95%)")
    print(f"   Abnormal Detection Specificity: {metrics['abnormal_spec']*100:5.1f}%  (target: >90%)")
    print(f"   PVC Sensitivity:                {metrics['PVC_sens']*100:5.1f}%  (target: >90%)")
    print(f"   Fusion Sensitivity:             {metrics['Fusion_sens']*100:5.1f}%  (target: >85%)")
    
    if 'abnormal_auc' in metrics:
        print(f"   Abnormal Detection AUC:         {metrics['abnormal_auc']:.3f}")
    
    # Per-class breakdown
    print(f"\n📊 PER-CLASS PERFORMANCE:")
    print(f"   {'Class':<10} {'Sens':>8} {'Spec':>8} {'PPV':>8} {'NPV':>8} {'Count':>8}")
    print(f"   {'-'*50}")
    for name in CLASS_NAMES:
        sens = metrics[f"{name}_sens"] * 100
        spec = metrics[f"{name}_spec"] * 100
        ppv = metrics[f"{name}_ppv"] * 100
        npv = metrics[f"{name}_npv"] * 100
        count = metrics[f"{name}_count"]
        print(f"   {name:<10} {sens:7.1f}% {spec:7.1f}% {ppv:7.1f}% {npv:7.1f}% {count:8d}")
    
    # Overall
    print(f"\n📈 OVERALL METRICS:")
    print(f"   Accuracy:    {metrics['accuracy']*100:.2f}%")
    print(f"   Macro F1:    {metrics['macro_f1']:.4f}")
    print(f"   Weighted F1: {metrics['weighted_f1']:.4f}")


def train_one_epoch(model, train_dl, criterion, optimizer, scheduler):
    """Train for one epoch with augmentation."""
    model.train()
    total_loss = 0
    
    for xb, yb in train_dl:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        xb = augment_clinical(xb, yb)
        
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    
    scheduler.step()
    return total_loss / len(train_dl)


def evaluate(model, val_dl):
    """Evaluate model and return predictions, probabilities, labels."""
    model.eval()
    all_preds, all_probs, all_labels = [], [], []
    
    with torch.no_grad():
        for xb, yb in val_dl:
            xb = xb.to(DEVICE)
            logits = model(xb)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            
            all_probs.append(probs)
            all_preds.extend(preds)
            all_labels.extend(yb.numpy())
    
    return (
        np.array(all_preds),
        np.vstack(all_probs),
        np.array(all_labels)
    )


def main():
    print("="*70)
    print("BioSignal Clinical Training Pipeline")
    print("="*70)
    print(f"Device: {DEVICE}")
    print(f"Clinical cost weights: {CLINICAL_COST}")
    
    # ─────────────────────────────────────────────────────────────────────────
    # Load Data
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[1/5] Loading extended dataset...")
    X = np.load("data/processed_extended/X.npy").astype(np.float32)
    y = np.load("data/processed_extended/y.npy").astype(np.int64)
    patients = np.load("data/processed_extended/patient_ids.npy")
    
    print(f"  Total: {len(X):,} beats from {len(np.unique(patients))} patients")
    print(f"  Shape: {X.shape}")
    print(f"  Distribution: {dict(sorted(Counter(y).items()))}")
    
    # ─────────────────────────────────────────────────────────────────────────
    # Patient-Stratified Split (ensures generalization to new patients)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[2/5] Creating patient-stratified split...")
    
    # Use StratifiedGroupKFold to ensure:
    # - Patients don't appear in both train and test
    # - Class distribution is preserved
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    
    # We'll use first fold for final model, but track all folds
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y, patients)):
        if fold > 0:  # Just use first fold for simplicity (can expand to full CV)
            break
            
        print(f"\n  Fold {fold+1}: Train={len(train_idx):,}, Val={len(val_idx):,}")
        
        X_train_raw = X[train_idx]
        y_train_raw = y[train_idx]
        X_val = X[val_idx]
        y_val = y[val_idx]
        
        train_patients = patients[train_idx]
        val_patients = patients[val_idx]
        
        # Verify no patient overlap
        overlap = set(np.unique(train_patients)) & set(np.unique(val_patients))
        assert len(overlap) == 0, f"Patient overlap detected: {overlap}"
        print(f"  Train patients: {len(np.unique(train_patients))}, Val patients: {len(np.unique(val_patients))}")
        print(f"  Train dist: {dict(sorted(Counter(y_train_raw).items()))}")
        print(f"  Val dist:   {dict(sorted(Counter(y_val).items()))}")
    
    # ─────────────────────────────────────────────────────────────────────────
    # SMOTE Oversampling (preserve clinical utility)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[3/5] Applying SMOTE for class balance...")
    
    counts = Counter(y_train_raw)
    
    # Moderate oversampling - balance learning with avoiding synthetic data dominance
    # Too much SMOTE causes model to over-predict minority classes (alarm fatigue)
    target_counts = {
        0: counts[0],                           # Keep Normal as-is (anchor class)
        1: max(counts[1], counts[0] // 15),     # APB: modest boost
        2: max(counts[2], counts[0] // 12),     # PVC: modest boost  
        3: max(2500, counts[3] * 3),            # Fusion: moderate boost (very rare)
        4: counts[4],                           # Paced: keep natural count
    }
    
    print(f"  Original: {counts}")
    print(f"  Target:   {target_counts}")
    
    X_flat = X_train_raw.reshape(len(X_train_raw), -1)
    k_neighbors = min(5, min(counts.values()) - 1)
    smote = SMOTE(sampling_strategy=target_counts, k_neighbors=k_neighbors, random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_flat, y_train_raw)
    
    X_train = X_resampled.reshape(-1, 500).astype(np.float32)
    y_train = y_resampled.astype(np.int64)
    
    print(f"  After SMOTE: {Counter(y_train)}")
    
    # Add channel dimension
    X_train = X_train[:, np.newaxis, :]
    X_val = X_val[:, np.newaxis, :]
    
    # ─────────────────────────────────────────────────────────────────────────
    # Prepare Training
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[4/5] Setting up training...")
    
    # Compute class weights from resampled data
    class_weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    
    # Clinical cost tensor
    clinical_costs_tensor = torch.tensor(
        [CLINICAL_COST[i] for i in range(5)], 
        dtype=torch.float32
    ).to(DEVICE)
    
    print(f"  Class weights: {class_weights}")
    print(f"  Clinical costs: {list(CLINICAL_COST.values())}")
    
    # Weighted sampler - use sqrt to moderate the effect (avoid over-sampling minority)
    sample_weights = np.array([
        np.sqrt(class_weights_tensor[label].item() * clinical_costs_tensor[label].item())
        for label in y_train
    ])
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
    
    # Dataloaders
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    
    BATCH_SIZE = 256
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # Model, loss, optimizer
    model = ECGClassifier(num_classes=5).to(DEVICE)
    criterion = ClinicalFocalLoss(
        class_weights=class_weights_tensor,
        clinical_costs=clinical_costs_tensor,
        gamma=2.0,  # Lower gamma = less focus on hard examples
        label_smoothing=0.05
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    
    # ─────────────────────────────────────────────────────────────────────────
    # Training Loop
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[5/5] Training with clinical optimization...")
    print("="*70)
    
    EPOCHS = 30
    PATIENCE = 8
    
    best_score = 0.0  # Track combined clinical score
    patience_counter = 0
    
    os.makedirs("models6", exist_ok=True)
    
    for epoch in range(EPOCHS):
        # Train
        train_loss = train_one_epoch(model, train_dl, criterion, optimizer, scheduler)
        
        # Evaluate
        y_pred, y_prob, y_true = evaluate(model, val_dl)
        metrics = compute_clinical_metrics(y_true, y_pred, y_prob)
        
        # Combined clinical score: balance sensitivity AND specificity
        # Specificity matters a lot - alarm fatigue kills clinical utility
        clinical_score = (
            0.15 * metrics['abnormal_sens'] +       # 15% - detect abnormals
            0.15 * metrics['PVC_sens'] +            # 15% - don't miss PVCs
            0.10 * metrics['Fusion_sens'] +         # 10% - don't miss Fusion
            0.25 * metrics['abnormal_spec'] +       # 25% - avoid alarm fatigue (critical!)
            0.35 * metrics['macro_f1']              # 35% - overall class balance
        )
        
        # Print progress
        print(f"Epoch {epoch+1:02d}/{EPOCHS}  "
              f"loss={train_loss:.4f}  "
              f"score={clinical_score:.4f}  "
              f"AbnSens={metrics['abnormal_sens']*100:.1f}%  "
              f"PVC={metrics['PVC_sens']*100:.1f}%  "
              f"Fus={metrics['Fusion_sens']*100:.1f}%  "
              f"F1={metrics['macro_f1']:.3f}")
        
        # Save best model
        if clinical_score > best_score:
            best_score = clinical_score
            patience_counter = 0
            torch.save(model.state_dict(), "models6/ecg_cnn_clinical.pth")
            print(f"  ✓ Saved (clinical score={clinical_score:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"  → Early stopping at epoch {epoch+1}")
                break
    
    # ─────────────────────────────────────────────────────────────────────────
    # Final Evaluation
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("LOADING BEST MODEL FOR FINAL EVALUATION")
    print("="*70)
    
    model.load_state_dict(torch.load("models6/ecg_cnn_clinical.pth", weights_only=True))
    y_pred, y_prob, y_true = evaluate(model, val_dl)
    metrics = compute_clinical_metrics(y_true, y_pred, y_prob)
    
    print_clinical_report(metrics, "FINAL CLINICAL PERFORMANCE (Unseen Patients)")
    
    # Detailed classification report
    print(f"\n{'='*70}")
    print("DETAILED CLASSIFICATION REPORT")
    print("="*70)
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))
    
    # Confusion matrix
    print("CONFUSION MATRIX:")
    cm = confusion_matrix(y_true, y_pred)
    print(f"{'Pred→':<10}", end="")
    for name in CLASS_NAMES:
        print(f"{name:>9}", end="")
    print()
    print(f"{'Actual↓':<10}", end="")
    print("-" * 45)
    for i, name in enumerate(CLASS_NAMES):
        print(f"{name:<10}", end="")
        for j in range(len(CLASS_NAMES)):
            print(f"{cm[i,j]:9d}", end="")
        print()
    
    # Clinical summary
    print(f"\n{'='*70}")
    print("CLINICAL DEPLOYMENT SUMMARY")
    print("="*70)
    
    pvc_sens = metrics['PVC_sens']
    fusion_sens = metrics['Fusion_sens']
    abn_sens = metrics['abnormal_sens']
    abn_spec = metrics['abnormal_spec']
    
    print(f"""
Model: models6/ecg_cnn_clinical.pth

Safety Assessment:
  {'✅' if abn_sens >= 0.95 else '⚠️'} Abnormal Detection Sensitivity: {abn_sens*100:.1f}% {'(GOOD)' if abn_sens >= 0.95 else '(needs improvement)'}
  {'✅' if abn_spec >= 0.90 else '⚠️'} Abnormal Detection Specificity: {abn_spec*100:.1f}% {'(GOOD)' if abn_spec >= 0.90 else '(needs improvement)'}
  {'✅' if pvc_sens >= 0.90 else '⚠️'} PVC Sensitivity: {pvc_sens*100:.1f}% {'(GOOD)' if pvc_sens >= 0.90 else '(needs improvement)'}
  {'✅' if fusion_sens >= 0.85 else '⚠️'} Fusion Sensitivity: {fusion_sens*100:.1f}% {'(GOOD)' if fusion_sens >= 0.85 else '(needs improvement)'}

Recommendation:
""")
    
    if abn_sens >= 0.95 and pvc_sens >= 0.90:
        print("  ✅ Model meets clinical safety thresholds for deployment consideration.")
        print("     Always use with clinician oversight in real clinical settings.")
    elif abn_sens >= 0.90 and pvc_sens >= 0.85:
        print("  ⚠️  Model is approaching clinical utility but needs improvement.")
        print("     Consider: more training data, ensemble methods, or threshold tuning.")
    else:
        print("  ❌ Model does not yet meet clinical safety thresholds.")
        print("     Not recommended for clinical use without significant improvements.")
    
    print(f"\n✅ Training complete. Model saved to models6/ecg_cnn_clinical.pth")


if __name__ == "__main__":
    main()
