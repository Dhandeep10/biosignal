import numpy as np

print("Extracting a real PVC beat from your dataset...")
X = np.load('data/processed2/X.npy', mmap_mode='r')
y = np.load('data/processed2/y.npy', mmap_mode='r')

# Find the first PVC beat (Class 2)
pvc_idx = np.where(y == 2)[0][0]
real_pvc_signal = X[pvc_idx].astype(float)

np.save("real_pvc_beat.npy", real_pvc_signal)
print("✅ Saved 'real_pvc_beat.npy'. Drop this into Streamlit!")
