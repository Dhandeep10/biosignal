# import numpy as np
# import os
# from contextlib import asynccontextmanager
# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel, Field
# from typing import List


# # Try ensemble loader first, fall back to single model
# try:
#     from api.ensemble_loader import load_model, predict
#     USE_ENSEMBLE = True
# except ImportError:
#     from api.model_loader import load_model, predict
#     USE_ENSEMBLE = False


import numpy as np
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List

# Force the use of the single model loader
from api.model_loader import load_model, predict
from api.tools import calculate_hrv, get_rr_intervals, detect_r_peaks

# Point to your new 5-class model
MODEL_PATH = os.getenv("BIOSIGNAL_MODEL_PATH", "models6/ecg_5class.pth")
CONFIDENCE_THRESHOLD = float(os.getenv("BIOSIGNAL_CONFIDENCE_THRESHOLD", "0.70"))
MAX_ZERO_CROSSINGS = int(os.getenv("BIOSIGNAL_MAX_ZERO_CROSSINGS", "150"))

@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model(MODEL_PATH)
    yield

app = FastAPI(title="BioSignal API", lifespan=lifespan)

# ... [the rest of your code stays exactly the same]
from api.tools import calculate_hrv, get_rr_intervals, detect_r_peaks

# MODEL_PATH = os.getenv("BIOSIGNAL_MODEL_PATH", "models4/ecg_cnn_best.pth")
# MODEL_PATH = "models6/ecg_5class.pth"
# CONFIDENCE_THRESHOLD = float(os.getenv("BIOSIGNAL_CONFIDENCE_THRESHOLD", "0.75"))
# MAX_ZERO_CROSSINGS = int(os.getenv("BIOSIGNAL_MAX_ZERO_CROSSINGS", "150"))

# @asynccontextmanager
# async def lifespan(_app: FastAPI):
#     load_model(MODEL_PATH)
#     yield

# app = FastAPI(title="BioSignal API", lifespan=lifespan)

class SignalInput(BaseModel):
    signal: List[float] = Field(..., min_length=500, max_length=5000, description="Raw ECG signal array")
    sample_rate: int = Field(360, ge=100, le=1000)

class PredictionOutput(BaseModel):
    classification: str
    raw_class: str
    confidence: float
    heart_rate: float
    is_abnormal: bool

class HRVInput(BaseModel):
    signal: List[float]
    sample_rate: int = Field(360, ge=100, le=1000)

def _inconclusive(raw_class: str = "Unknown", is_abnormal: bool = False) -> PredictionOutput:
    return PredictionOutput(
        classification="Inconclusive",
        raw_class=raw_class,
        confidence=0.0,
        heart_rate=0.0,
        is_abnormal=is_abnormal,
    )

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/api/predict", response_model=PredictionOutput)
async def api_predict(body: SignalInput):
    sig = np.asarray(body.signal, dtype=np.float32)

    if not np.isfinite(sig).all():
        raise HTTPException(status_code=400, detail="Signal contains non-finite values")

    std_val = float(np.std(sig))
    if std_val < 1e-8:
        return _inconclusive()

    sig_norm = (sig - float(np.mean(sig))) / (std_val + 1e-8)

    zero_crossings = len(np.where(np.diff(np.sign(sig_norm)))[0])
    if zero_crossings > MAX_ZERO_CROSSINGS:
        return _inconclusive()

    peaks = detect_r_peaks(sig_norm, fs=body.sample_rate)

    if len(peaks) == 0:
        return _inconclusive()

    center_idx = peaks[len(peaks) // 2]
    start, end = center_idx - 180, center_idx + 180

    if start < 0 or end > len(sig_norm):
        return _inconclusive()

    window = sig_norm[start:end].tolist()

    raw_class, display_class, conf = predict(window)

    rr_intervals = get_rr_intervals(sig_norm.tolist(), body.sample_rate)
    heart_rate = float(60000.0 / np.mean(rr_intervals)) if rr_intervals else 0.0

    final_class = display_class if conf >= CONFIDENCE_THRESHOLD else "Inconclusive"
    suspected_abnormal = raw_class not in {"Normal", "Unknown"}

    return PredictionOutput(
        classification=final_class,
        raw_class=raw_class,
        confidence=round(float(conf), 4),
        heart_rate=round(float(heart_rate), 1),
        is_abnormal=suspected_abnormal,
    )

@app.post("/api/tools/hrv")
async def api_hrv(body: HRVInput):
    rr = get_rr_intervals(body.signal, body.sample_rate)
    if not rr or len(rr) < 2:
        raise HTTPException(400, "Insufficient R-peaks for HRV analysis")

    return calculate_hrv(rr)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)