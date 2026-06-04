# import numpy as np
# import wfdb
# from scipy.signal import find_peaks, resample

# print("📡 Connecting to PhysioNet...")
# print("Downloading from MIT-BIH Normal Sinus Rhythm Database (Unseen Data)...")

# # 'nsrdb' is sampled at 128 Hz. We download about 15 seconds of data.
# record = wfdb.rdrecord('16265', pn_dir='nsrdb', sampfrom=0, sampto=2000)

# # Grab the first ECG lead
# raw_signal = record.p_signal[:, 0]

# print("✅ Data downloaded! Resampling from 128 Hz to 360 Hz...")

# # Calculate the new number of samples for 360 Hz
# # Original length * (Target Rate / Original Rate)
# new_length = int(len(raw_signal) * (360 / 128))
# resampled_signal = resample(raw_signal, new_length)

# print("✅ Resampling complete. Locating heartbeats...")

# # Find the R-peaks in the newly resampled 360Hz signal
# peaks, _ = find_peaks(resampled_signal, distance=200, prominence=0.5)

# if len(peaks) < 2:
#     print("Could not find enough clear heartbeats.")
# else:
#     # Grab the second peak
#     main_peak = peaks[1]
    
#     # Slice exactly 500 samples centered around the R-peak
#     start_idx = main_peak - 250
#     end_idx = main_peak + 250
    
#     truly_wild_window = resampled_signal[start_idx:end_idx]
    
#     # Save it for Streamlit
#     filename = "truly_unseen_ecg.npy"
#     np.save(filename, truly_wild_window)
    
#     print(f"✅ Success! Extracted a perfect 500-sample window.")
#     print(f"Saved as '{filename}'. Go drop it in Streamlit!")


import numpy as np
import wfdb
from scipy.signal import resample

print("📡 Connecting to PhysioNet...")
print("Downloading from St. Petersburg INCART Database (Unseen Abnormal Data)...")

record = wfdb.rdrecord('I01', pn_dir='incartdb', sampfrom=0, sampto=20000)
annotation = wfdb.rdann('I01', 'atr', pn_dir='incartdb', sampfrom=0, sampto=20000)

raw_signal = record.p_signal[:, 1]

# Find all PVCs ('V')
pvc_indices = [i for i, sym in enumerate(annotation.symbol) if sym == 'V']

# --- THE FIX: Grab a PVC safely in the middle of the recording ---
safe_pvcs = [idx for idx in pvc_indices if annotation.sample[idx] > 2000]

if not safe_pvcs:
    print("No safe PVC found in this segment.")
else:
    # Grab the first safe PVC
    original_pvc_sample = annotation.sample[safe_pvcs[0]]
    
    print("✅ Data downloaded! Resampling from 257 Hz to 360 Hz...")
    
    new_length = int(len(raw_signal) * (360 / 257))
    resampled_signal = resample(raw_signal, new_length)
    
    new_pvc_sample = int(original_pvc_sample * (360 / 257))
    
    start_idx = new_pvc_sample - 250
    end_idx = new_pvc_sample + 250
    
    truly_wild_abnormal = resampled_signal[start_idx:end_idx]
    
    filename = "truly_unseen_abnormal_ecg.npy"
    np.save(filename, truly_wild_abnormal)
    
    print(f"✅ Success! Extracted a perfect 500-sample window.")
    print(f"Saved as '{filename}'. Go drop it in Streamlit!")