import torch
import numpy as np
from model import ResidualBlock, ECGCNN # Adjust imports based on your actual model file

# 1. Load the exact production model
model = ECGCNN()
model.load_state_dict(torch.load("models/ecg_cnn.pth", map_location="cpu"))
model.eval()

# 2. Create 1000 samples of pure random Gaussian noise
noise = np.random.randn(1000)

# 3. Format it for the model (Batch=1, Channels=1, Length=1000)
# Convert to float32 tensor
noise_tensor = torch.tensor(noise, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

# 4. Predict
with torch.no_grad():
    outputs = model(noise_tensor)
    probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
    confidence, predicted_class = torch.max(probabilities, 0)

# Mapping classes (adjust if your classes are ordered differently)
classes = ["Normal", "AFib", "PVC", "Paced", "Other"] 

print(f"Prediction on Pure Noise: {classes[predicted_class.item()]}")
print(f"Confidence: {confidence.item():.2%}")