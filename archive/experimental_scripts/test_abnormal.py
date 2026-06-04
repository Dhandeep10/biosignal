import numpy as np
import requests
import json

print("Loading data and finding a Fusion beat (Class 3)...")
X = np.load('data/processed2/X.npy', mmap_mode='r')
y = np.load('data/processed2/y.npy', mmap_mode='r')

# Grab the first Fusion beat
idx = np.where(y==3)[0][0]
sig = X[idx].astype(float).tolist()

print("Sending to local API...")
response = requests.post(
    'http://127.0.0.1:8000/api/predict',
    json={'signal': sig, 'sample_rate': 360},
    timeout=30
)

print("\n--- API Response ---")
print(json.dumps(response.json(), indent=2))
