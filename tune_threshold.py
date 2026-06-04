#!/usr/bin/env python3
"""
tune_threshold.py - Find optimal threshold for clinical screening

For screening use case:
  - Prioritize HIGH SENSITIVITY (don't miss abnormals)
  - Accept lower specificity (more false alarms OK)
  - Find threshold that achieves target sensitivity (e.g., 95%)
"""
import torch
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve
from torch.utils.data import DataLoader, TensorDataset
from model import ECGClassifier
import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

CLASS_NAMES = ["Normal", "APB", "PVC", "Fusion", "Paced"]
ABNORMAL_CLASSES = {1, 2, 3}  # APB, PVC, Fusion


def load_model_and_data():
    """Load clinical model and validation data."""
    # Load model
    model = ECGClassifier(num_classes=5).to(DEVICE)
    model.load_state_dict(torch.load("models6/ecg_cnn_clinical.pth", weights_only=True))
    model.eval()
    
    # Load data and recreate same split
    from sklearn.model_selection import StratifiedGroupKFold
    
    X = np.load("data/processed_extended/X.npy").astype(np.float32)
    y = np.load("data/processed_extended/y.npy").astype(np.int64)
    patients = np.load("data/processed_extended/patient_ids.npy")
    
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for train_idx, val_idx in sgkf.split(X, y, patients):
        X_val = X[val_idx][:, np.newaxis, :]
        y_val = y[val_idx]
        break
    
    return model, X_val, y_val


def get_predictions(model, X_val):
    """Get probability predictions."""
    val_ds = TensorDataset(torch.from_numpy(X_val))
    val_dl = DataLoader(val_ds, batch_size=256, shuffle=False)
    
    all_probs = []
    with torch.no_grad():
        for (xb,) in val_dl:
            xb = xb.to(DEVICE)
            logits = model(xb)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
    
    return np.vstack(all_probs)


def find_screening_threshold(y_true, probs, target_sensitivity=0.95):
    """
    Find threshold that achieves target sensitivity for abnormal detection.
    
    Returns threshold and corresponding metrics.
    """
    # Convert to binary: abnormal vs normal
    y_binary = np.isin(y_true, list(ABNORMAL_CLASSES)).astype(int)
    abnormal_prob = probs[:, list(ABNORMAL_CLASSES)].sum(axis=1)
    
    # Get ROC curve
    fpr, tpr, thresholds = roc_curve(y_binary, abnormal_prob)
    
    # Find threshold that achieves target sensitivity
    # tpr = sensitivity, so find where tpr >= target
    valid_idx = np.where(tpr >= target_sensitivity)[0]
    
    if len(valid_idx) == 0:
        print(f"⚠️  Cannot achieve {target_sensitivity*100}% sensitivity")
        best_idx = np.argmax(tpr)
    else:
        # Among those achieving target sensitivity, pick highest specificity
        best_idx = valid_idx[np.argmin(fpr[valid_idx])]
    
    threshold = thresholds[best_idx]
    sensitivity = tpr[best_idx]
    specificity = 1 - fpr[best_idx]
    
    return threshold, sensitivity, specificity


def evaluate_at_threshold(y_true, probs, threshold):
    """Evaluate performance at a specific threshold."""
    y_binary = np.isin(y_true, list(ABNORMAL_CLASSES)).astype(int)
    abnormal_prob = probs[:, list(ABNORMAL_CLASSES)].sum(axis=1)
    
    y_pred_binary = (abnormal_prob >= threshold).astype(int)
    
    tp = ((y_binary == 1) & (y_pred_binary == 1)).sum()
    fn = ((y_binary == 1) & (y_pred_binary == 0)).sum()
    fp = ((y_binary == 0) & (y_pred_binary == 1)).sum()
    tn = ((y_binary == 0) & (y_pred_binary == 0)).sum()
    
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    
    return {
        'sensitivity': sens,
        'specificity': spec,
        'ppv': ppv,
        'npv': npv,
        'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn
    }


def main():
    print("="*70)
    print("ECG Screening Threshold Tuning")
    print("="*70)
    
    print("\nLoading model and data...")
    model, X_val, y_val = load_model_and_data()
    
    print("Getting predictions...")
    probs = get_predictions(model, X_val)
    
    # Calculate default threshold (0.5) metrics
    print("\n" + "="*70)
    print("DEFAULT THRESHOLD (0.5)")
    print("="*70)
    default_metrics = evaluate_at_threshold(y_val, probs, 0.5)
    print(f"  Sensitivity: {default_metrics['sensitivity']*100:.1f}%")
    print(f"  Specificity: {default_metrics['specificity']*100:.1f}%")
    print(f"  PPV:         {default_metrics['ppv']*100:.1f}%")
    print(f"  NPV:         {default_metrics['npv']*100:.1f}%")
    
    # Find thresholds for different sensitivity targets
    print("\n" + "="*70)
    print("SCREENING THRESHOLDS (Abnormal Detection)")
    print("="*70)
    
    targets = [0.99, 0.95, 0.90, 0.85, 0.80]
    results = []
    
    print(f"\n{'Target Sens':<12} {'Threshold':<12} {'Actual Sens':<12} {'Specificity':<12} {'NPV':<12}")
    print("-" * 60)
    
    for target in targets:
        thresh, sens, spec = find_screening_threshold(y_val, probs, target)
        metrics = evaluate_at_threshold(y_val, probs, thresh)
        results.append((target, thresh, metrics))
        
        print(f"{target*100:>10.0f}%  {thresh:>10.3f}  {sens*100:>10.1f}%  {spec*100:>10.1f}%  {metrics['npv']*100:>10.1f}%")
    
    # Recommend screening threshold
    print("\n" + "="*70)
    print("RECOMMENDATION FOR SCREENING")
    print("="*70)
    
    # Find 95% sensitivity threshold
    thresh_95, sens_95, spec_95 = find_screening_threshold(y_val, probs, 0.95)
    metrics_95 = evaluate_at_threshold(y_val, probs, thresh_95)
    
    print(f"""
For screening (prioritize not missing abnormals):

  Recommended threshold: {thresh_95:.3f}
  
  Expected Performance:
    • Sensitivity: {sens_95*100:.1f}% (catches {sens_95*100:.0f}% of abnormal beats)
    • Specificity: {spec_95*100:.1f}% (false alarm rate: {(1-spec_95)*100:.0f}%)
    • NPV: {metrics_95['npv']*100:.1f}% (if model says "normal", {metrics_95['npv']*100:.0f}% chance it's truly normal)
  
  Clinical interpretation:
    • Beats flagged as "abnormal" need clinician review
    • Beats flagged as "normal" are very likely normal (NPV {metrics_95['npv']*100:.0f}%)
    • About {(1-spec_95)*100:.0f}% false alarm rate - acceptable for screening
""")
    
    # Save recommended threshold
    config = {
        'screening_threshold': float(thresh_95),
        'expected_sensitivity': float(sens_95),
        'expected_specificity': float(spec_95),
        'expected_npv': float(metrics_95['npv']),
    }
    
    import json
    with open("models6/screening_config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    print(f"✅ Saved screening config to models6/screening_config.json")
    
    # Show what this means in practice
    n_abnormal = np.isin(y_val, list(ABNORMAL_CLASSES)).sum()
    n_normal = len(y_val) - n_abnormal
    
    print(f"\n" + "="*70)
    print("WHAT THIS MEANS IN PRACTICE")
    print("="*70)
    print(f"""
On a dataset like the validation set ({len(y_val):,} beats):
  • True abnormals: {n_abnormal:,} beats
  • True normals: {n_normal:,} beats

With screening threshold {thresh_95:.3f}:
  • Correctly flagged abnormals: {metrics_95['tp']:,} ({sens_95*100:.0f}%)
  • Missed abnormals: {metrics_95['fn']:,} ({(1-sens_95)*100:.0f}%)
  • False alarms (normal flagged as abnormal): {metrics_95['fp']:,}
  • Correctly cleared normals: {metrics_95['tn']:,}

Clinical workflow:
  1. Model screens all beats
  2. Beats with abnormal_prob >= {thresh_95:.3f} → flag for review
  3. Beats with abnormal_prob < {thresh_95:.3f} → likely normal, low priority
""")


if __name__ == "__main__":
    main()
