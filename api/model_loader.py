import torch
import os
import sys
import numpy as np
from typing import Optional, Tuple

# Ensure the root directory is in the path so we can import the model definition
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import ECGClassifier

# Metal Performance Shaders (MPS) configuration for Mac
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

RAW_CLASS_NAMES = ["Normal", "APB", "PVC", "Fusion", "Paced"]

DISPLAY_CLASSES = {
    "Normal": "Normal",
    "APB": "APB",
    "PVC": "PVC",
    "Fusion": "Inconclusive",
    "Paced": "Paced",
}

MODEL_PATH = os.getenv("BIOSIGNAL_MODEL_PATH", "models4/ecg_cnn_best.pth")

_MODEL_HOLDER: dict[str, Optional[ECGClassifier]] = {"model": None}

def load_model(path: str = MODEL_PATH) -> None:
    """Load model weights into the classifier architecture."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"No model file found at {path}")

    m = ECGClassifier(num_classes=5).to(DEVICE)
    m.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    m.eval()
    _MODEL_HOLDER["model"] = m
    print(f"Production model loaded on {DEVICE} from {path}")

def predict(signal_array: list[float]) -> Tuple[str, str, float]:
    """
    Predict class for one 360-sample ECG beat.

    Returns:
    - raw_label: class from trained model head
    - display_label: class after conservative clinical mapping
    - confidence: max softmax probability
    """
    model_opt = _MODEL_HOLDER["model"]
    if model_opt is None:
        raise RuntimeError("Model is not loaded. Call load_model() first.")
    model: torch.nn.Module = model_opt

    x = torch.tensor(np.asarray(signal_array, dtype=np.float32)).view(1, 1, -1).to(DEVICE)

    with torch.no_grad():
        logits = model.forward(x)
        probs = torch.softmax(logits, dim=1)[0]

    conf, idx = torch.max(probs, dim=0)

    raw_label = RAW_CLASS_NAMES[idx.item()]
    display_label = DISPLAY_CLASSES.get(raw_label, "Inconclusive")

    return raw_label, display_label, round(float(conf.item()), 4)