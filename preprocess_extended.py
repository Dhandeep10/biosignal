# preprocess_extended.py
# Preprocesses additional PhysioNet databases (SVDB, INCART) and merges with MIT-BIH
#
# Databases:
#   - SVDB (MIT-BIH Supraventricular): 78 records, more APB beats
#   - INCART (St Petersburg): 75 records, 12-lead, more Fusion/PVC
#
# Run after downloading:
#   python preprocess_extended.py

import wfdb
import numpy as np
from scipy.signal import butter, filtfilt, resample
from collections import Counter
import os

# ─────────────────────────────────────────────────────────────────────────────
# ANNOTATION MAPPING (PhysioNet symbols → our 5 classes)
# ─────────────────────────────────────────────────────────────────────────────
# Reference: https://archive.physionet.org/physiobank/annotations.shtml

BEAT_LABELS = {
    # Normal beats (class 0)
    "N": 0,   # Normal beat
    "L": 0,   # Left bundle branch block beat
    "R": 0,   # Right bundle branch block beat
    "e": 0,   # Atrial escape beat
    "j": 0,   # Nodal (junctional) escape beat
    
    # APB - Atrial Premature Beat (class 1)
    "A": 1,   # Atrial premature beat
    "a": 1,   # Aberrated atrial premature beat
    "S": 1,   # Supraventricular premature beat
    "J": 1,   # Nodal (junctional) premature beat
    
    # PVC - Premature Ventricular Contraction (class 2)
    "V": 2,   # Premature ventricular contraction
    "E": 2,   # Ventricular escape beat
    
    # Fusion (class 3)
    "F": 3,   # Fusion of ventricular and normal beat
    
    # Paced (class 4)
    "/": 4,   # Paced beat
    "f": 4,   # Fusion of paced and normal beat
}

CLASS_NAMES = ["Normal", "APB", "PVC", "Fusion", "Paced"]


def bandpass_filter(signal, lowcut=0.5, highcut=50.0, fs=360, order=4):
    """Apply bandpass filter to remove baseline wander and high-freq noise."""
    nyq = fs / 2
    low = lowcut / nyq
    high = min(highcut / nyq, 0.99)  # Prevent filter instability
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, signal)


def segment_beats(signal, annotations, window=250, fs=360, target_fs=360):
    """
    Extract fixed-size windows around each annotated beat.
    
    Args:
        signal: 1D array of ECG samples
        annotations: wfdb annotation object
        window: half-window size (total = 2*window = 500 samples)
        fs: original sampling frequency
        target_fs: target sampling frequency (360 Hz for MIT-BIH compatibility)
    
    Returns:
        beats: array of shape (N, 2*window)
        labels: array of shape (N,)
    """
    beats, labels = [], []
    
    # Resample if needed
    if fs != target_fs:
        num_samples = int(len(signal) * target_fs / fs)
        signal = resample(signal, num_samples)
        # Adjust annotation positions
        scale = target_fs / fs
        samples = (annotations.sample * scale).astype(int)
    else:
        samples = annotations.sample
    
    for sample, symbol in zip(samples, annotations.symbol):
        if symbol not in BEAT_LABELS:
            continue
        start, end = sample - window, sample + window
        if start < 0 or end > len(signal):
            continue
        beats.append(signal[start:end])
        labels.append(BEAT_LABELS[symbol])
    
    return np.array(beats) if beats else np.array([]).reshape(0, 2*window), np.array(labels)


def preprocess_record(record_path, target_fs=360):
    """Process a single record from any PhysioNet database."""
    record = wfdb.rdrecord(record_path)
    
    # Try to read annotations (different databases use different extensions)
    ann = None
    for ext in ["atr", "ari", "ecg"]:
        try:
            ann = wfdb.rdann(record_path, ext)
            break
        except:
            continue
    
    if ann is None:
        raise ValueError(f"No annotations found for {record_path}")
    
    # Use first channel (lead II preferred, else lead 0)
    lead_names = [s.lower() if s else '' for s in record.sig_name]
    if 'ii' in lead_names:
        channel = lead_names.index('ii')
    elif 'mlii' in lead_names:
        channel = lead_names.index('mlii')
    else:
        channel = 0
    
    signal = record.p_signal[:, channel]
    fs = record.fs
    
    # Filter and normalize
    signal = bandpass_filter(signal, fs=fs)
    signal = (signal - signal.mean()) / (signal.std() + 1e-8)
    
    return segment_beats(signal, ann, fs=fs, target_fs=target_fs)


def process_database(db_path, db_name, patient_id_offset=0):
    """
    Process all records in a database directory.
    
    Args:
        db_path: path to database directory (e.g., "data/raw/svdb")
        db_name: name for logging
        patient_id_offset: offset to add to patient IDs to avoid collisions
    
    Returns:
        all_beats, all_labels, all_patient_ids
    """
    all_beats, all_labels, all_patient_ids = [], [], []
    
    if not os.path.exists(db_path):
        print(f"  ⚠ {db_name} not found at {db_path}")
        return [], [], []
    
    # Find all header files
    hea_files = [f for f in os.listdir(db_path) if f.endswith(".hea")]
    
    if not hea_files:
        print(f"  ⚠ No .hea files found in {db_path}")
        return [], [], []
    
    print(f"\n{'='*60}")
    print(f"Processing {db_name}: {len(hea_files)} records")
    print(f"{'='*60}")
    
    for hea in sorted(hea_files):
        rec_name = hea.replace(".hea", "")
        rec_path = os.path.join(db_path, rec_name)
        
        # Extract patient ID from record name
        try:
            patient_id = int(''.join(filter(str.isdigit, rec_name))) + patient_id_offset
        except:
            patient_id = hash(rec_name) % 10000 + patient_id_offset
        
        try:
            beats, labels = preprocess_record(rec_path)
            if len(beats) > 0:
                all_beats.append(beats)
                all_labels.append(labels)
                all_patient_ids.append(np.full(len(beats), patient_id))
                
                # Show class distribution for this record
                dist = Counter(labels)
                dist_str = ", ".join([f"{CLASS_NAMES[k]}:{v}" for k, v in sorted(dist.items())])
                print(f"  ✓ {rec_name}: {len(beats)} beats ({dist_str})")
        except Exception as e:
            print(f"  ✗ {rec_name}: {e}")
    
    return all_beats, all_labels, all_patient_ids


def main():
    print("=" * 60)
    print("BioSignal Extended Preprocessing")
    print("=" * 60)
    
    # ─────────────────────────────────────────────────────────────────────────
    # 1. Load existing MIT-BIH data
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[1/4] Loading existing MIT-BIH data...")
    
    existing_X = np.load("data/processed2/X.npy")
    existing_y = np.load("data/processed2/y.npy")
    existing_pids = np.load("data/processed2/patient_ids.npy")
    
    print(f"  MIT-BIH: {len(existing_X)} beats, {len(np.unique(existing_pids))} patients")
    print(f"  Distribution: {dict(Counter(existing_y))}")
    
    all_beats = [existing_X]
    all_labels = [existing_y]
    all_patient_ids = [existing_pids]
    
    # ─────────────────────────────────────────────────────────────────────────
    # 2. Process SVDB (MIT-BIH Supraventricular) - More APB beats
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[2/4] Processing SVDB (Supraventricular)...")
    
    beats, labels, pids = process_database(
        "data/raw/svdb", 
        "SVDB",
        patient_id_offset=1000  # Offset to avoid collision with MIT-BIH (100-234)
    )
    
    if beats:
        all_beats.extend(beats)
        all_labels.extend(labels)
        all_patient_ids.extend(pids)
        
        combined_labels = np.concatenate(labels)
        print(f"\n  SVDB Total: {len(combined_labels)} beats")
        print(f"  Distribution: {dict(Counter(combined_labels))}")
    
    # ─────────────────────────────────────────────────────────────────────────
    # 3. Process INCART (St Petersburg) - More Fusion and varied morphologies
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[3/4] Processing INCART (St Petersburg)...")
    
    beats, labels, pids = process_database(
        "data/raw/incartdb",
        "INCART", 
        patient_id_offset=2000  # Offset to avoid collision
    )
    
    if beats:
        all_beats.extend(beats)
        all_labels.extend(labels)
        all_patient_ids.extend(pids)
        
        combined_labels = np.concatenate(labels)
        print(f"\n  INCART Total: {len(combined_labels)} beats")
        print(f"  Distribution: {dict(Counter(combined_labels))}")
    
    # ─────────────────────────────────────────────────────────────────────────
    # 4. Combine and save
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[4/4] Combining datasets...")
    
    X = np.concatenate(all_beats)
    y = np.concatenate(all_labels)
    patient_ids = np.concatenate(all_patient_ids)
    
    print(f"\n{'='*60}")
    print("FINAL COMBINED DATASET")
    print(f"{'='*60}")
    print(f"Total beats: {len(X)}")
    print(f"Unique patients: {len(np.unique(patient_ids))}")
    print(f"Beat shape: {X.shape[1]} samples")
    print(f"\nClass distribution:")
    for class_id, name in enumerate(CLASS_NAMES):
        count = np.sum(y == class_id)
        pct = 100 * count / len(y)
        print(f"  {name:8s}: {count:7d} ({pct:5.1f}%)")
    
    # Save extended dataset
    os.makedirs("data/processed_extended", exist_ok=True)
    np.save("data/processed_extended/X.npy", X)
    np.save("data/processed_extended/y.npy", y)
    np.save("data/processed_extended/patient_ids.npy", patient_ids)
    
    print(f"\n✅ Saved to data/processed_extended/")
    print(f"   X.npy: {X.shape}")
    print(f"   y.npy: {y.shape}")
    print(f"   patient_ids.npy: {patient_ids.shape}")
    
    # Show improvement over original
    orig_fusion = np.sum(existing_y == 3)
    new_fusion = np.sum(y == 3)
    orig_apb = np.sum(existing_y == 1)
    new_apb = np.sum(y == 1)
    
    print(f"\n{'='*60}")
    print("IMPROVEMENT SUMMARY")
    print(f"{'='*60}")
    print(f"Fusion beats: {orig_fusion} → {new_fusion} ({new_fusion/orig_fusion:.1f}x increase)")
    print(f"APB beats:    {orig_apb} → {new_apb} ({new_apb/orig_apb:.1f}x increase)")


if __name__ == "__main__":
    main()
