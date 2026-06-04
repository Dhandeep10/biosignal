# tests/conftest.py — Pytest fixtures for BioSignal Copilot
import pytest
import numpy as np
import sys
import os

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Change to project root so relative paths work
os.chdir(PROJECT_ROOT)


@pytest.fixture
def sample_normal_signal():
    """Generate a synthetic normal-ish ECG signal."""
    np.random.seed(42)
    t = np.linspace(0, 1.4, 500)
    # Simulated QRS complex
    signal = (
        0.8 * np.exp(-((t - 0.5) ** 2) / 0.001) +  # R peak
        -0.2 * np.exp(-((t - 0.45) ** 2) / 0.002) +  # Q wave
        -0.1 * np.exp(-((t - 0.55) ** 2) / 0.002) +  # S wave
        0.1 * np.sin(2 * np.pi * 1.2 * t) +  # P and T waves approximation
        0.02 * np.random.randn(500)  # Noise
    )
    return signal.astype(np.float32)


@pytest.fixture
def sample_noisy_signal():
    """Generate high-frequency noise (should be rejected)."""
    np.random.seed(42)
    return np.random.randn(500).astype(np.float32)


@pytest.fixture
def sample_flatline():
    """Generate flatline signal (should be rejected)."""
    return np.zeros(500, dtype=np.float32)


@pytest.fixture
def real_normal_beat():
    """Load a real normal beat from the dataset."""
    X = np.load("data/processed2/X.npy", mmap_mode='r')
    y = np.load("data/processed2/y.npy", mmap_mode='r')
    normal_idx = np.where(y == 0)[0][0]
    return X[normal_idx].astype(np.float32)


@pytest.fixture
def real_pvc_beat():
    """Load a real PVC beat from the dataset."""
    X = np.load("data/processed2/X.npy", mmap_mode='r')
    y = np.load("data/processed2/y.npy", mmap_mode='r')
    pvc_idx = np.where(y == 2)[0][0]
    return X[pvc_idx].astype(np.float32)


@pytest.fixture
def real_apb_beat():
    """Load a real APB beat from the dataset."""
    X = np.load("data/processed2/X.npy", mmap_mode='r')
    y = np.load("data/processed2/y.npy", mmap_mode='r')
    apb_idx = np.where(y == 1)[0][0]
    return X[apb_idx].astype(np.float32)


@pytest.fixture(scope="session")
def api_client():
    """Create a test client for the FastAPI app.
    
    Uses scope="session" so models load once per test run.
    TestClient handles lifespan events automatically.
    """
    from fastapi.testclient import TestClient
    from api.main import app
    # Using 'with' ensures lifespan events (load_model) run
    with TestClient(app) as client:
        yield client
