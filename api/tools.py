# api/tools.py
import numpy as np
from scipy.signal import find_peaks

def calculate_hrv(rr_intervals_ms: list) -> dict:
    """HRV metrics from R-R intervals in milliseconds."""
    rr = np.array(rr_intervals_ms, dtype=float)
    if len(rr) < 2:
        return {"error": "Insufficient R-R intervals"}

    diff = np.diff(rr)
    heart_rate = float(60000 / rr.mean())

    quality_flag = "ok"
    if len(rr) < 4:
        quality_flag = "low_rr_count"
    elif np.std(rr) < 2.0:
        quality_flag = "very_low_variability"

    return {
        "mean_rr_ms": round(float(rr.mean()), 2),
        "sdnn_ms": round(float(rr.std()), 2),
        "rmssd_ms": round(float(np.sqrt((diff ** 2).mean())), 2),
        "pnn50_pct": round(float((np.abs(diff) > 50).mean() * 100), 2),
        "heart_rate": round(heart_rate, 1),
        "quality_flag": quality_flag,
    }

def detect_r_peaks(signal: np.ndarray, fs: int = 360) -> np.ndarray:
    """Detect candidate R-peaks for a normalized ECG signal."""
    if signal.size == 0 or not np.isfinite(signal).all():
        return np.array([], dtype=int)

    min_rr_samples = max(1, int(fs * 0.25))
    prominence = max(float(np.std(signal)) * 0.4, 0.05)

    peaks, _ = find_peaks(
        signal,
        distance=min_rr_samples,
        prominence=prominence,
        width=(2, 80),
    )

    return peaks

def get_rr_intervals(signal: list, fs: int = 360) -> list:
    """Detect R-peaks and return R-R intervals in milliseconds."""
    sig = np.asarray(signal, dtype=float)
    if sig.size < max(10, fs // 2) or not np.isfinite(sig).all():
        return []

    peaks = detect_r_peaks(sig, fs=fs)

    if len(peaks) < 2:
        return []

    rr_samples = np.diff(peaks)
    return (rr_samples / float(fs) * 1000.0).tolist()