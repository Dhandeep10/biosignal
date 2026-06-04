# api/ensemble_loader.py — Ensemble Inference for A+ Performance
#
# Averages predictions from all 5 fold models for:
#   - Lower variance
#   - Better minority class recall
#   - More robust confidence estimates

import torch
import os
import sys
import numpy as np
from typing import Optional, Tuple, List

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import ECGClassifier

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

RAW_CLASS_NAMES = ["Normal", "APB", "PVC", "Fusion", "Paced"]

DISPLAY_CLASSES = {
    "Normal": "Normal",
    "APB": "APB",
    "PVC": "PVC",
    "Fusion": "Fusion",  # Now we actually try to detect it!
    "Paced": "Paced",
}

# Per-class confidence thresholds (calibrated based on class difficulty)
CLASS_THRESHOLDS = {
    "Normal": 0.70,   # Lower threshold - safe to report
    "APB": 0.55,      # Lower - we want to catch these (ensemble gives ~68%)
    "PVC": 0.60,      # Moderate
    "Fusion": 0.50,   # Much lower - any detection is valuable
    "Paced": 0.75,    # High confidence needed
}

DEFAULT_MODEL_DIR = os.getenv("BIOSIGNAL_MODEL_DIR", "models4")
FALLBACK_MODEL_DIR = "models4"

_ENSEMBLE_HOLDER: dict[str, Optional[List[ECGClassifier]]] = {"models": None}


def load_ensemble(model_dir: str = DEFAULT_MODEL_DIR) -> None:
    """Load all fold models for ensemble inference."""
    
    # Try primary model dir, fall back to models4 if not available
    if not os.path.exists(model_dir) or not any(f.endswith('.pth') for f in os.listdir(model_dir)):
        print(f"Model directory {model_dir} not found or empty, falling back to {FALLBACK_MODEL_DIR}")
        model_dir = FALLBACK_MODEL_DIR
    
    models = []
    fold_files = sorted([f for f in os.listdir(model_dir) if f.startswith("ecg_cnn_fold") and f.endswith(".pth")])
    
    if not fold_files:
        # Fall back to single best model
        best_path = os.path.join(model_dir, "ecg_cnn_best.pth")
        if os.path.exists(best_path):
            fold_files = ["ecg_cnn_best.pth"]
        else:
            raise FileNotFoundError(f"No model files found in {model_dir}")
    
    for fname in fold_files:
        path = os.path.join(model_dir, fname)
        m = ECGClassifier(num_classes=5).to(DEVICE)
        m.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        m.eval()
        models.append(m)
        print(f"Loaded {fname}")
    
    _ENSEMBLE_HOLDER["models"] = models
    print(f"Ensemble loaded: {len(models)} models on {DEVICE}")


def predict_ensemble(signal_array: list[float]) -> Tuple[str, str, float, dict]:
    """
    Ensemble prediction with averaged probabilities.
    
    Returns:
    - raw_label: class from averaged ensemble
    - display_label: mapped display class
    - confidence: averaged confidence
    - all_probs: dict of per-class probabilities
    """
    models = _ENSEMBLE_HOLDER["models"]
    if models is None or len(models) == 0:
        raise RuntimeError("Ensemble not loaded. Call load_ensemble() first.")
    
    x = torch.tensor(np.asarray(signal_array, dtype=np.float32)).view(1, 1, -1).to(DEVICE)
    
    # Average predictions across all models
    all_probs = []
    with torch.no_grad():
        for model in models:
            logits = model.forward(x)
            probs = torch.softmax(logits, dim=1)[0]
            all_probs.append(probs.cpu().numpy())
    
    # Average probabilities
    avg_probs = np.mean(all_probs, axis=0)
    
    # Get prediction
    idx = int(np.argmax(avg_probs))
    conf = float(avg_probs[idx])
    
    raw_label = RAW_CLASS_NAMES[idx]
    display_label = DISPLAY_CLASSES.get(raw_label, "Inconclusive")
    
    # Apply per-class confidence threshold
    threshold = CLASS_THRESHOLDS.get(raw_label, 0.75)
    if conf < threshold:
        display_label = "Inconclusive"
    
    # Return per-class probabilities for debugging
    probs_dict = {name: float(avg_probs[i]) for i, name in enumerate(RAW_CLASS_NAMES)}
    
    return raw_label, display_label, round(conf, 4), probs_dict


def predict(signal_array: list[float]) -> Tuple[str, str, float]:
    """
    Backward-compatible predict function.
    Returns: (raw_label, display_label, confidence)
    """
    raw_label, display_label, conf, _ = predict_ensemble(signal_array)
    return raw_label, display_label, conf


# For backward compatibility with api/model_loader.py interface
def load_model(path: str = None) -> None:
    """Backward compatible - loads ensemble from the same directory as the path."""
    if path:
        # Extract directory from file path
        model_dir = os.path.dirname(path) or DEFAULT_MODEL_DIR
    else:
        model_dir = DEFAULT_MODEL_DIR
    load_ensemble(model_dir)
