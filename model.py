# model.py
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size=7):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=kernel_size//2),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(channels, channels, kernel_size, padding=kernel_size//2),
            nn.BatchNorm1d(channels),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.block(x))  # skip connection

class ECGClassifier(nn.Module):
    """
    Input:  (batch, 1, 360)
    Output: (batch, 5)
    """
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            # Stem
            nn.Conv1d(1, 32, kernel_size=11, padding=5),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),        # 360 -> 180
            nn.Dropout(0.2),

            # Residual Block 1
            ResidualBlock(32, kernel_size=7),
            nn.Conv1d(32, 64, kernel_size=1),   # channel expansion
            nn.MaxPool1d(2),        # 180 -> 90
            nn.Dropout(0.2),

            # Residual Block 2
            ResidualBlock(64, kernel_size=5),
            nn.Conv1d(64, 128, kernel_size=1),  # channel expansion
            nn.MaxPool1d(2),        # 90 -> 45
            nn.Dropout(0.2),

            # Residual Block 3
            ResidualBlock(128, kernel_size=5),
        )
        # Global average pool — works on MPS, no fixed size needed
        self.gap = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x).squeeze(-1)
        x = self.classifier(x)
        return x