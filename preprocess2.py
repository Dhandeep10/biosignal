# preprocess.py
import wfdb
import numpy as np
from scipy.signal import butter, filtfilt
from collections import Counter
import os

BEAT_LABELS = {
    "N": 0, "L": 0, "R": 0,
    "A": 1, "V": 2, "F": 3, "/": 4,
}
CLASS_NAMES = ["Normal", "APB", "PVC", "Fusion", "Paced"]

def bandpass_filter(signal, lowcut=0.5, highcut=50.0, fs=360, order=4):
    nyq = fs / 2
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return filtfilt(b, a, signal)

# ── CHANGED: window=180 -> window=250 (Expands context from 360 to 500 samples)
def segment_beats(signal, annotations, window=250):
    beats, labels = [], []
    for sample, symbol in zip(annotations.sample, annotations.symbol):
        if symbol not in BEAT_LABELS:
            continue
        start, end = sample - window, sample + window
        if start < 0 or end > len(signal):
            continue
        beats.append(signal[start:end])
        labels.append(BEAT_LABELS[symbol])
    return np.array(beats), np.array(labels)

def preprocess_record(record_path):
    record = wfdb.rdrecord(record_path)
    annots = wfdb.rdann(record_path, "atr")
    signal = record.p_signal[:, 0]
    signal = bandpass_filter(signal, fs=record.fs)
    signal = (signal - signal.mean()) / (signal.std() + 1e-8)
    return segment_beats(signal, annots)

all_beats, all_labels, all_patient_ids = [], [], []  # ← added patient list

RECORDS = [f"data/raw/{r}" for r in os.listdir("data/raw") if r.endswith(".hea")]

for hea in RECORDS:
    rec_path = hea.replace(".hea", "")
    patient_id = int(os.path.basename(rec_path))  # e.g. "101" from "data/raw/101"
    try:
        beats, labels = preprocess_record(rec_path)
        all_beats.append(beats)
        all_labels.append(labels)
        all_patient_ids.append(np.full(len(beats), patient_id))  # ← tag every beat with patient ID
        print(f"Processed {rec_path}: {len(beats)} beats")
    except Exception as e:
        print(f"Skipped {rec_path}: {e}")

X          = np.concatenate(all_beats)
y          = np.concatenate(all_labels)
patient_ids = np.concatenate(all_patient_ids)  # ← shape (N,)

print(f"\nClass distribution: {Counter(y)}")
print(f"Total beats: {len(X)} (New shape: {X.shape[1]} samples per beat)")
print(f"Unique patients: {np.unique(patient_ids)}")

os.makedirs("data/processed2", exist_ok=True)
np.save("data/processed2/X.npy", X)
np.save("data/processed2/y.npy", y)
np.save("data/processed2/patient_ids.npy", patient_ids)  # ← new