import numpy as np

print("Extracting a real Normal beat from your dataset...")
X = np.load('data/processed2/X.npy', mmap_mode='r')
y = np.load('data/processed2/y.npy', mmap_mode='r')

# Find the first true 'Normal' beat (Class 0)
normal_idx = np.where(y == 0)[0][0]
real_normal_signal = X[normal_idx].astype(float)

np.save("real_normal_beat.npy", real_normal_signal)
print("✅ Saved 'real_normal_beat.npy'. Drop this into Streamlit!")
