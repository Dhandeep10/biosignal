# evaluate_ensemble.py — Comprehensive evaluation with ensemble inference
#
# Evaluates the ensemble model and produces clinical-grade metrics

import argparse
import os
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import label_binarize
from model import ECGClassifier

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
CLASS_NAMES = ["Normal", "APB", "PVC", "Fusion", "Paced"]

parser = argparse.ArgumentParser(description="Evaluate ensemble models")
parser.add_argument("--data-dir", default="data/processed2")
parser.add_argument("--model-dir", default="models5")
parser.add_argument("--fallback-dir", default="models4")
args = parser.parse_args()


def load_models(model_dir, fallback_dir):
    """Load all fold models for ensemble."""
    if not os.path.exists(model_dir):
        model_dir = fallback_dir
        print(f"Using fallback model directory: {fallback_dir}")
    
    models = []
    fold_files = sorted([f for f in os.listdir(model_dir) 
                         if f.startswith("ecg_cnn_fold") and f.endswith(".pth")])
    
    if not fold_files:
        best_path = os.path.join(model_dir, "ecg_cnn_best.pth")
        if os.path.exists(best_path):
            fold_files = ["ecg_cnn_best.pth"]
    
    for fname in fold_files:
        path = os.path.join(model_dir, fname)
        m = ECGClassifier(num_classes=5).to(DEVICE)
        m.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        m.eval()
        models.append(m)
    
    print(f"Loaded {len(models)} models from {model_dir}")
    return models


def ensemble_predict(models, X_batch):
    """Average predictions across all models."""
    all_probs = []
    with torch.no_grad():
        for model in models:
            logits = model(X_batch)
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())
    
    avg_probs = np.mean(all_probs, axis=0)
    return avg_probs


def evaluate_on_dataset(models, X, y, batch_size=256):
    """Full evaluation with all metrics."""
    all_probs = []
    all_labels = []
    
    dataset = TensorDataset(
        torch.from_numpy(X[:, np.newaxis, :]), 
        torch.from_numpy(y)
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    for xb, yb in loader:
        xb = xb.to(DEVICE)
        probs = ensemble_predict(models, xb)
        all_probs.append(probs)
        all_labels.append(yb.numpy())
    
    all_probs = np.vstack(all_probs)
    all_labels = np.concatenate(all_labels)
    all_preds = np.argmax(all_probs, axis=1)
    
    return all_preds, all_probs, all_labels


def calculate_calibration_error(probs, labels, n_bins=10):
    """Calculate Expected Calibration Error."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels)
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if in_bin.sum() > 0:
            bin_accuracy = accuracies[in_bin].mean()
            bin_confidence = confidences[in_bin].mean()
            bin_weight = in_bin.sum() / len(labels)
            ece += bin_weight * abs(bin_accuracy - bin_confidence)
    
    return ece


def print_clinical_metrics(y_true, y_pred, y_prob):
    """Print comprehensive clinical metrics."""
    print("\n" + "=" * 70)
    print("CLINICAL PERFORMANCE METRICS")
    print("=" * 70)
    
    # Basic accuracy
    accuracy = (y_pred == y_true).mean()
    print(f"\nOverall Accuracy: {accuracy:.4f}")
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2, 3, 4], zero_division=0
    )
    
    print("\n" + "-" * 70)
    print(f"{'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print("-" * 70)
    
    for i, name in enumerate(CLASS_NAMES):
        print(f"{name:<12} {precision[i]:>10.3f} {recall[i]:>10.3f} {f1[i]:>10.3f} {support[i]:>10d}")
    
    # Macro and weighted averages
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    print("-" * 70)
    print(f"{'Macro Avg':<12} {precision.mean():>10.3f} {recall.mean():>10.3f} {macro_f1:>10.3f}")
    print(f"{'Weighted Avg':<12} {'-':>10} {'-':>10} {weighted_f1:>10.3f}")
    
    # AUC-ROC (one-vs-rest)
    print("\n" + "-" * 70)
    print("AUC-ROC (One-vs-Rest):")
    print("-" * 70)
    
    y_true_bin = label_binarize(y_true, classes=[0, 1, 2, 3, 4])
    
    for i, name in enumerate(CLASS_NAMES):
        if y_true_bin[:, i].sum() > 0:  # Only if class exists in test set
            auc = roc_auc_score(y_true_bin[:, i], y_prob[:, i])
            print(f"  {name:<12}: {auc:.4f}")
    
    # Calibration
    ece = calculate_calibration_error(y_prob, y_true)
    print(f"\nExpected Calibration Error: {ece:.4f}")
    
    # Confusion matrix
    print("\n" + "-" * 70)
    print("Confusion Matrix (rows=true, cols=predicted):")
    print("-" * 70)
    
    cm = confusion_matrix(y_true, y_pred)
    header = f"{'':>12}" + "".join(f"{n:>10}" for n in CLASS_NAMES)
    print(header)
    
    for i, row in enumerate(cm):
        row_str = f"{CLASS_NAMES[i]:>12}" + "".join(f"{v:>10d}" for v in row)
        print(row_str)
    
    # Clinical safety metrics
    print("\n" + "-" * 70)
    print("CLINICAL SAFETY METRICS:")
    print("-" * 70)
    
    # Sensitivity for each arrhythmia (critical: want high recall)
    for i, name in enumerate(CLASS_NAMES):
        if name != "Normal":
            mask = y_true == i
            if mask.sum() > 0:
                sensitivity = (y_pred[mask] == i).mean()
                print(f"  {name} Sensitivity: {sensitivity:.3f} ({(y_pred[mask] == i).sum()}/{mask.sum()})")
    
    # Normal specificity (avoiding false positives)
    normal_mask = y_true == 0
    normal_correct = (y_pred[normal_mask] == 0).sum()
    normal_total = normal_mask.sum()
    print(f"  Normal Specificity: {normal_correct/normal_total:.3f} ({normal_correct}/{normal_total})")
    
    return macro_f1


# ── Main ─────────────────────────────────────────────────────────────────────
print("Loading data...")
X = np.load(os.path.join(args.data_dir, "X.npy")).astype(np.float32)
y = np.load(os.path.join(args.data_dir, "y.npy")).astype(np.int64)
patients = np.load(os.path.join(args.data_dir, "patient_ids.npy"))

print(f"Dataset: {len(X)} beats, {len(np.unique(patients))} patients")
print(f"Class distribution: {dict(zip(CLASS_NAMES, np.bincount(y)))}")

# Load ensemble
models = load_models(args.model_dir, args.fallback_dir)

# Evaluate
print("\nRunning evaluation...")
preds, probs, labels = evaluate_on_dataset(models, X, y)

# Print results
macro_f1 = print_clinical_metrics(labels, preds, probs)

# Final grade
print("\n" + "=" * 70)
print("FINAL ASSESSMENT")
print("=" * 70)

fusion_recall = (preds[labels == 3] == 3).mean() if (labels == 3).sum() > 0 else 0
apb_recall = (preds[labels == 1] == 1).mean() if (labels == 1).sum() > 0 else 0

if macro_f1 >= 0.75 and fusion_recall >= 0.50 and apb_recall >= 0.60:
    print("✅ Grade: A+ (All targets met)")
elif macro_f1 >= 0.65 and fusion_recall >= 0.30 and apb_recall >= 0.40:
    print("⚠️  Grade: B+ (Some targets met)")
else:
    print(f"❌ Grade: Below target")
    print(f"   Macro F1: {macro_f1:.3f} (target: 0.75)")
    print(f"   Fusion Recall: {fusion_recall:.3f} (target: 0.50)")
    print(f"   APB Recall: {apb_recall:.3f} (target: 0.60)")

print("=" * 70)
