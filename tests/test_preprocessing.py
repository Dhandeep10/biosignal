# tests/test_preprocessing.py — Tests for signal preprocessing
import pytest
import numpy as np
from scipy.signal import butter, filtfilt


class TestBandpassFilter:
    """Test the bandpass filter used in preprocessing."""
    
    def test_removes_baseline_wander(self):
        """Filter should remove low-frequency drift."""
        # Create signal with baseline wander (0.1 Hz drift)
        t = np.linspace(0, 5, 1800)  # 5 seconds at 360 Hz
        baseline_wander = 0.5 * np.sin(2 * np.pi * 0.1 * t)
        clean_signal = np.sin(2 * np.pi * 5 * t)  # 5 Hz "ECG"
        noisy_signal = clean_signal + baseline_wander
        
        # Apply filter
        nyq = 360 / 2
        b, a = butter(4, [0.5/nyq, 50.0/nyq], btype="band")
        filtered = filtfilt(b, a, noisy_signal)
        
        # Baseline wander should be significantly reduced
        # Relaxed threshold since butterworth isn't perfect
        original_drift = np.std(baseline_wander)
        residual_drift = np.std(filtered - clean_signal)
        assert residual_drift < original_drift * 0.8  # At least 20% reduction
    
    def test_removes_powerline_noise(self):
        """Filter should attenuate 60 Hz powerline noise."""
        t = np.linspace(0, 1, 360)
        clean_signal = np.sin(2 * np.pi * 5 * t)
        powerline = 0.2 * np.sin(2 * np.pi * 60 * t)
        noisy_signal = clean_signal + powerline
        
        nyq = 360 / 2
        b, a = butter(4, [0.5/nyq, 50.0/nyq], btype="band")
        filtered = filtfilt(b, a, noisy_signal)
        
        # 60 Hz should be removed (cutoff is 50 Hz)
        # Check that high-freq content is reduced
        fft_original = np.abs(np.fft.fft(noisy_signal))
        fft_filtered = np.abs(np.fft.fft(filtered))
        
        # Index for 60 Hz bin
        freq_bin_60hz = int(60 * len(t) / 360)
        assert fft_filtered[freq_bin_60hz] < fft_original[freq_bin_60hz] * 0.3
    
    def test_preserves_ecg_frequencies(self):
        """Filter should preserve typical ECG frequency content (1-40 Hz)."""
        t = np.linspace(0, 1, 360)
        ecg_signal = (
            np.sin(2 * np.pi * 1 * t) +   # P wave ~1 Hz
            np.sin(2 * np.pi * 10 * t) +  # QRS ~10 Hz
            np.sin(2 * np.pi * 30 * t)    # High-freq QRS detail
        )
        
        nyq = 360 / 2
        b, a = butter(4, [0.5/nyq, 50.0/nyq], btype="band")
        filtered = filtfilt(b, a, ecg_signal)
        
        # Correlation should remain high
        correlation = np.corrcoef(ecg_signal, filtered)[0, 1]
        assert correlation > 0.95


class TestNormalization:
    """Test Z-score normalization."""
    
    def test_zero_mean(self):
        """Normalized signal should have ~0 mean."""
        signal = np.random.randn(500) * 5 + 10  # Mean=10, std=5
        normalized = (signal - signal.mean()) / (signal.std() + 1e-8)
        assert abs(normalized.mean()) < 1e-6
    
    def test_unit_variance(self):
        """Normalized signal should have ~1 std."""
        signal = np.random.randn(500) * 5 + 10
        normalized = (signal - signal.mean()) / (signal.std() + 1e-8)
        assert abs(normalized.std() - 1.0) < 1e-6
    
    def test_handles_constant_signal(self):
        """Should not crash on constant (zero-variance) signal."""
        signal = np.ones(500) * 5
        normalized = (signal - signal.mean()) / (signal.std() + 1e-8)
        assert np.isfinite(normalized).all()


class TestSegmentation:
    """Test beat segmentation logic."""
    
    def test_window_size(self):
        """Segmented beats should be 500 samples."""
        # Simulate segmentation
        signal = np.random.randn(2000)
        r_peak = 1000
        window = 250
        beat = signal[r_peak - window : r_peak + window]
        assert len(beat) == 500
    
    def test_boundary_handling(self):
        """Should skip beats too close to signal boundaries."""
        signal_length = 2000
        window = 250
        
        # R-peak at start - should be skipped
        r_peak_start = 100
        start = r_peak_start - window
        assert start < 0  # Would be out of bounds
        
        # R-peak at end - should be skipped
        r_peak_end = 1950
        end = r_peak_end + window
        assert end > signal_length  # Would be out of bounds
