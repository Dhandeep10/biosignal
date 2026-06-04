import numpy as np

print("Generating synthetic ECG signal...")

# Create an array of 500 samples (perfect length for your CNN)
x = np.linspace(0, 500, 500)

# 1. Baseline wander (simulates breathing/movement)
baseline = np.sin(x / 20) * 0.1

# 2. P-wave (Atrial contraction - small bump before the main spike)
p_wave = np.exp(-((x - 180) / 10)**2) * 0.2

# 3. QRS Complex (Ventricular contraction - the big sharp spike)
qrs = np.exp(-((x - 250) / 5)**2) * 2.0

# 4. T-wave (Ventricular relaxation - wider bump after the spike)
t_wave = np.exp(-((x - 320) / 15)**2) * 0.5

# 5. Add a tiny bit of realistic sensor noise
noise = np.random.normal(0, 0.02, 500)

# Combine everything into one signal
synthetic_signal = baseline + p_wave + qrs + t_wave + noise

# Save to a new .npy file
filename = "perfect_beat.npy"
np.save(filename, synthetic_signal)

print(f"✅ Success! Saved as '{filename}'")
print(f"Shape: {synthetic_signal.shape}, Max Voltage: {synthetic_signal.max():.2f}, Min Voltage: {synthetic_signal.min():.2f}")
