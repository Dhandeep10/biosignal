import numpy as np
import wfdb
from scipy.signal import find_peaks

print("📡 Connecting to PhysioNet...")
print("Downloading Patient Record 119 from MIT-BIH Arrhythmia Database...")

# wfdb streams the record directly from the internet. 
# We'll grab the first 2000 samples (about 5.5 seconds of recording).
record = wfdb.rdrecord('119', pn_dir='mitdb', sampfrom=0, sampto=2000)

# MIT-BIH has 2 leads (channels). We'll grab Lead II (the first column).
raw_signal = record.p_signal[:, 0]

print("✅ Data downloaded! Locating heartbeats...")

# Find the R-peaks in the raw signal
# distance=200 ensures we don't accidentally count a T-wave as an R-peak
peaks, _ = find_peaks(raw_signal, distance=200, prominence=0.5)

if len(peaks) < 2:
    print("Could not find enough clear heartbeats in this segment.")
else:
    # Let's grab the second peak in the recording (usually cleaner than the very first one)
    main_peak = peaks[1]
    
    # Slice exactly 500 samples centered around the R-peak
    start_idx = main_peak - 250
    end_idx = main_peak + 250
    
    real_world_window = raw_signal[start_idx:end_idx]
    
    # Save it for Streamlit
    filename = "physionet_wild_ecg.npy"
    np.save(filename, real_world_window)
    
    print(f"✅ Success! Extracted a perfect 500-sample window.")
    print(f"Saved as '{filename}'. Go drop it in Streamlit!")
