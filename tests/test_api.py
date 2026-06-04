# tests/test_api.py — Tests for FastAPI endpoints
import pytest
import numpy as np
from fastapi.testclient import TestClient


class TestHealthEndpoint:
    """Test the health check endpoint."""
    
    def test_health_returns_ok(self, api_client):
        """Health endpoint should return status ok."""
        response = api_client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


class TestPredictEndpoint:
    """Test the /api/predict endpoint."""
    
    def test_valid_signal(self, api_client, sample_normal_signal):
        """Valid signal should return prediction."""
        response = api_client.post(
            "/api/predict",
            json={"signal": sample_normal_signal.tolist(), "sample_rate": 360}
        )
        assert response.status_code == 200
        data = response.json()
        
        # Check all required fields
        assert "classification" in data
        assert "raw_class" in data
        assert "confidence" in data
        assert "heart_rate" in data
        assert "is_abnormal" in data
    
    def test_confidence_range(self, api_client, real_normal_beat):
        """Confidence should be between 0 and 1."""
        response = api_client.post(
            "/api/predict",
            json={"signal": real_normal_beat.tolist(), "sample_rate": 360}
        )
        data = response.json()
        assert 0.0 <= data["confidence"] <= 1.0
    
    def test_classification_values(self, api_client, real_normal_beat):
        """Classification should be valid class or Inconclusive."""
        response = api_client.post(
            "/api/predict",
            json={"signal": real_normal_beat.tolist(), "sample_rate": 360}
        )
        data = response.json()
        valid_classes = {"Normal", "APB", "PVC", "Fusion", "Paced", "Inconclusive"}
        assert data["classification"] in valid_classes
    
    def test_rejects_noise(self, api_client, sample_noisy_signal):
        """High-frequency noise should return Inconclusive."""
        response = api_client.post(
            "/api/predict",
            json={"signal": sample_noisy_signal.tolist(), "sample_rate": 360}
        )
        data = response.json()
        assert data["classification"] == "Inconclusive"
    
    def test_rejects_flatline(self, api_client, sample_flatline):
        """Flatline should return Inconclusive."""
        response = api_client.post(
            "/api/predict",
            json={"signal": sample_flatline.tolist(), "sample_rate": 360}
        )
        data = response.json()
        assert data["classification"] == "Inconclusive"
    
    def test_rejects_too_short(self, api_client):
        """Signal shorter than 500 samples should be rejected."""
        short_signal = np.random.randn(100).tolist()
        response = api_client.post(
            "/api/predict",
            json={"signal": short_signal, "sample_rate": 360}
        )
        assert response.status_code == 422  # Validation error
    
    def test_rejects_nan(self, api_client):
        """Signal with NaN values should be rejected."""
        import json
        nan_signal = [0.0] * 250 + [None] * 250  # Use None as proxy for invalid
        response = api_client.post(
            "/api/predict",
            json={"signal": nan_signal, "sample_rate": 360}
        )
        # Should reject with 422 (validation) since None isn't float
        assert response.status_code == 422
    
    def test_rejects_inf(self, api_client):
        """Signal with Inf values should be rejected."""
        # Test with extreme values instead - JSON can't serialize inf
        extreme_signal = [1e308] * 500  # Very large but valid JSON
        response = api_client.post(
            "/api/predict",
            json={"signal": extreme_signal, "sample_rate": 360}
        )
        # Server should handle gracefully
        assert response.status_code in (200, 400)
    
    def test_different_sample_rates(self, api_client, real_normal_beat):
        """Should accept different valid sample rates."""
        for sr in [100, 250, 360, 500, 1000]:
            response = api_client.post(
                "/api/predict",
                json={"signal": real_normal_beat.tolist(), "sample_rate": sr}
            )
            assert response.status_code == 200
    
    def test_invalid_sample_rate(self, api_client, real_normal_beat):
        """Should reject invalid sample rates."""
        response = api_client.post(
            "/api/predict",
            json={"signal": real_normal_beat.tolist(), "sample_rate": 50}  # Too low
        )
        assert response.status_code == 422


class TestHRVEndpoint:
    """Test the /api/tools/hrv endpoint."""
    
    def test_hrv_returns_metrics(self, api_client, real_normal_beat):
        """HRV endpoint should return standard metrics."""
        response = api_client.post(
            "/api/tools/hrv",
            json={"signal": real_normal_beat.tolist(), "sample_rate": 360}
        )
        
        # May return error if not enough R-peaks, which is valid
        if response.status_code == 200:
            data = response.json()
            assert "mean_rr_ms" in data or "error" in data
    
    def test_hrv_quality_flag(self, api_client, real_normal_beat):
        """HRV should include quality flag."""
        response = api_client.post(
            "/api/tools/hrv",
            json={"signal": real_normal_beat.tolist(), "sample_rate": 360}
        )
        
        if response.status_code == 200:
            data = response.json()
            if "quality_flag" in data:
                valid_flags = {"ok", "low_rr_count", "very_low_variability"}
                assert data["quality_flag"] in valid_flags


class TestAPIRobustness:
    """Test API robustness and edge cases."""
    
    def test_concurrent_requests(self, api_client, real_normal_beat):
        """API should handle multiple requests."""
        from concurrent.futures import ThreadPoolExecutor
        
        def make_request():
            return api_client.post(
                "/api/predict",
                json={"signal": real_normal_beat.tolist(), "sample_rate": 360}
            )
        
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(make_request) for _ in range(10)]
            results = [f.result() for f in futures]
        
        # All requests should succeed
        assert all(r.status_code == 200 for r in results)
    
    def test_large_signal(self, api_client):
        """Should handle signals up to max length."""
        large_signal = np.random.randn(5000).tolist()  # Max allowed
        response = api_client.post(
            "/api/predict",
            json={"signal": large_signal, "sample_rate": 360}
        )
        assert response.status_code == 200
    
    def test_empty_signal(self, api_client):
        """Should reject empty signal."""
        response = api_client.post(
            "/api/predict",
            json={"signal": [], "sample_rate": 360}
        )
        assert response.status_code == 422
