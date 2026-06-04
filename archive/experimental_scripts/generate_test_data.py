import numpy as np
import matplotlib.pyplot as plt

def generate_ecg_variants():
    fs = 360  # Hz
    t = np.linspace(0, 2.8, 1000) # ~1000 samples
    
    # 1. GENERATE A "NORMAL-ISH" SIGNAL (Sine + Low Frequency)
    # This should ideally predict "Normal"
    normal_signal = np.sin(2 * np.pi * 1.2 * t) + 0.5 * np.sin(2 * np.pi * 2.4 * t)
    normal_signal += np.random.normal(0, 0.05, 1000) # Light noise
    np.save('test_normal.npy', normal_signal)
    
    # 2. GENERATE A "PVC-ISH" SIGNAL (Wide, slow waves)
    # PVCs are usually wider and slower than normal beats
    pvc_signal = np.sin(2 * np.pi * 0.8 * t) * 2.0 
    pvc_signal += np.random.normal(0, 0.1, 1000)
    np.save('test_pvc.npy', pvc_signal)
    
    # 3. GENERATE A "BRADYCARDIA" (Very slow heart rate)
    slow_signal = np.sin(2 * np.pi * 0.5 * t)
    np.save('test_slow.npy', slow_signal)

    print("Generated: test_normal.npy, test_pvc.npy, test_slow.npy")

if __name__ == "__main__":
    generate_ecg_variants()