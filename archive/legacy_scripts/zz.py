import requests
import numpy as np

# Generate 1000 samples of pure random noise
noise_signal = np.random.randn(1000).tolist()

# Send it to your API (adjust port if needed)
response = requests.post(
    "http://localhost:8000/api/predict",
    json={"signal": noise_signal, "sample_rate": 360}
)

print(response.json())