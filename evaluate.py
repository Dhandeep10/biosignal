import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold

from model import ECGClassifier

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
CLASS_NAMES = ["Normal", "APB", "PVC", "Fusion", "Paced"]

parser = argparse.ArgumentParser(description="Evaluate fold models with patient-stratified splits")
parser.add_argument("--data-dir", default="data/processed2", help="Directory containing X.npy/y.npy/patient_ids.npy")
parser.add_argument("--model-dir", default="models4", help="Directory containing ecg_cnn_fold{1..5}.pth")
args = parser.parse_args()

X = np.load(os.path.join(args.data_dir, "X.npy")).astype(np.float32)
y = np.load(os.path.join(args.data_dir, "y.npy")).astype(np.int64)
patients = np.load(os.path.join(args.data_dir, "patient_ids.npy"))

unique_patients = np.unique(patients)

# ── Same stratified split as train.py ────────────────────────────────────────
patient_dominant_class = []
for pid in unique_patients:
    mask   = patients == pid
    labels = y[mask]
    dominant = 0 if (labels == 0).mean() > 0.80 else 1
    patient_dominant_class.append(dominant)
patient_dominant_class = np.array(patient_dominant_class)

# ── Class distribution in full dataset ───────────────────────────────────────
print("=" * 57)
print("DATASET OVERVIEW")
print("=" * 57)
unique, counts = np.unique(y, return_counts=True)
for cls, cnt in zip(unique, counts):
    print(f"  {CLASS_NAMES[cls]:10s}: {cnt:6d} beats  ({cnt/len(y)*100:.1f}%)")
print(f"  {'TOTAL':10s}: {len(y):6d} beats")

# ── Collect predictions across ALL folds ─────────────────────────────────────
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

all_preds  = np.zeros(len(y), dtype=np.int64) - 1
all_labels = np.zeros(len(y), dtype=np.int64) - 1

fold_results = []

for fold, (train_idx, val_idx) in enumerate(skf.split(unique_patients, patient_dominant_class)):
    val_patients = unique_patients[val_idx]
    val_mask     = np.isin(patients, val_patients)

    X_val = X[val_mask][:, np.newaxis, :]
    y_val = y[val_mask]

    # Load the saved fold model
    model_path = os.path.join(args.model_dir, f"ecg_cnn_fold{fold+1}.pth")
    if not os.path.exists(model_path):
        print(f"  WARNING: {model_path} not found — skipping fold {fold+1}")
        continue

    model = ECGClassifier(num_classes=5).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    val_dl = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)

    fold_preds  = []
    fold_labels = []

    with torch.no_grad():
        for xb, yb in val_dl:
            xb = xb.to(DEVICE)
            preds = model(xb).argmax(dim=1).cpu().numpy()
            fold_preds.extend(preds)
            fold_labels.extend(yb.numpy())

    fold_preds  = np.array(fold_preds)
    fold_labels = np.array(fold_labels)

    # Store for global aggregation
    global_indices = np.where(val_mask)[0]
    all_preds[global_indices]  = fold_preds
    all_labels[global_indices] = fold_labels

    # Per-fold accuracy
    fold_acc = (fold_preds == fold_labels).mean()
    fold_results.append(fold_acc)

    print(f"\n{'='*57}")
    print(f"FOLD {fold+1} — Val patients: {val_patients}")
    print(f"  Overall accuracy: {fold_acc:.4f}")
    print()
    print(classification_report(
        fold_labels, fold_preds,
        target_names=CLASS_NAMES,
        digits=3,
        zero_division=0
    ))
    cm = confusion_matrix(fold_labels, fold_preds)
    print("  Confusion matrix (rows=true, cols=predicted):")
    header = f"{'':10s}" + "".join(f"{n:>10s}" for n in CLASS_NAMES)
    print(f"  {header}")
    for i, row in enumerate(cm):
        row_str = f"  {CLASS_NAMES[i]:10s}" + "".join(f"{v:10d}" for v in row)
        print(row_str)

# ── Global report across ALL folds ───────────────────────────────────────────
valid_mask = all_preds >= 0
all_preds  = all_preds[valid_mask]
all_labels = all_labels[valid_mask]

print(f"\n{'='*57}")
print("GLOBAL RESULTS (all folds combined)")
print(f"{'='*57}")
print(f"  Total beats evaluated: {len(all_preds)}")
print(f"  Overall accuracy:      {(all_preds == all_labels).mean():.4f}")
print(f"  Fold mean ± std:       {np.mean(fold_results):.4f} ± {np.std(fold_results):.4f}")
print()
print(classification_report(
    all_labels, all_preds,
    target_names=CLASS_NAMES,
    digits=3,
    zero_division=0
))

# ── Global confusion matrix ───────────────────────────────────────────────────
cm = confusion_matrix(all_labels, all_preds)
print("Global confusion matrix (rows=true, cols=predicted):")
header = f"{'':10s}" + "".join(f"{n:>10s}" for n in CLASS_NAMES)
print(f"{header}")
for i, row in enumerate(cm):
    row_str = f"{CLASS_NAMES[i]:10s}" + "".join(f"{v:10d}" for v in row)
    print(row_str)

# ── Per-class error analysis ──────────────────────────────────────────────────
print(f"\n{'='*57}")
print("PER-CLASS ERROR ANALYSIS")
print(f"{'='*57}")
for i, cls in enumerate(CLASS_NAMES):
    cls_mask    = all_labels == i
    total       = cls_mask.sum()
    if total == 0:
        continue
    correct     = ((all_preds == i) & cls_mask).sum()
    missed      = total - correct
    false_pos   = ((all_preds == i) & (all_labels != i)).sum()

    # What did the model predict instead when it missed this class?
    wrong_preds = all_preds[cls_mask & (all_preds != i)]
    confused_with = {}
    for wp in wrong_preds:
        confused_with[CLASS_NAMES[wp]] = confused_with.get(CLASS_NAMES[wp], 0) + 1
    confused_sorted = sorted(confused_with.items(), key=lambda x: -x[1])

    print(f"\n  {cls} ({total} beats):")
    print(f"    Recall:          {correct/total:.3f}  ({correct}/{total} correct)")
    print(f"    Missed:          {missed} beats")
    print(f"    False positives: {false_pos} beats predicted as {cls} but weren't")
    if confused_sorted:
        print("    When missed, confused with: ", end="")
        print(", ".join(f"{k}({v})" for k, v in confused_sorted))