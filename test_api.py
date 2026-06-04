import requests
import numpy as np

BASE_URL = "http://127.0.0.1:8000"

# -----------------------------
# 1. Health Check
# -----------------------------
def test_health():
    r = requests.get(f"{BASE_URL}/health", timeout=10)
    r.raise_for_status()
    assert r.json().get("status") == "ok"
    print("Health:", r.json())


# -----------------------------
# 2. Generate Dummy ECG Signal
# -----------------------------
def generate_signal(length=1000):
    _ = length

    # simple synthetic ECG-like waveform
    # signal = (
    #     0.6 * np.sin(2 * np.pi * 5 * t) +   # base rhythm
    #     0.2 * np.sin(2 * np.pi * 50 * t) +  # high freq noise
    #     0.1 * np.random.randn(length)       # randomness
    # )
    signal = np.load("data/processed2/X.npy")[2]
    return signal.tolist()


# -----------------------------
# 3. Predict Endpoint
# -----------------------------
def test_predict():
    signal = generate_signal()

    payload = {
        "signal": signal,
        "sample_rate": 360
    }

    r = requests.post(f"{BASE_URL}/api/predict", json=payload, timeout=20)
    r.raise_for_status()
    body = r.json()

    assert "classification" in body
    assert "confidence" in body
    assert "heart_rate" in body
    assert "is_abnormal" in body
    assert "raw_class" in body

    print("Signal length:", len(signal))
    print("\nPrediction Response:")
    print(body)


# -----------------------------
# 4. HRV Endpoint
# -----------------------------
def test_hrv():
    signal = generate_signal()

    payload = {
        "signal": signal,
        "sample_rate": 360
    }

    r = requests.post(f"{BASE_URL}/api/tools/hrv", json=payload, timeout=20)
    r.raise_for_status()
    body = r.json()

    assert "heart_rate" in body
    assert "sdnn_ms" in body
    assert "rmssd_ms" in body

    print("\nHRV Response:")
    print(body)


# -----------------------------
# Run All Tests
# -----------------------------
if __name__ == "__main__":
    test_health()
    test_predict()
    test_hrv()