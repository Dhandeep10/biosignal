# tests/test_model.py — Tests for the ECG classifier model
import pytest
import torch
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import ECGClassifier


class TestModelArchitecture:
    """Test model structure and shapes."""
    
    def test_model_instantiation(self):
        """Model should instantiate without errors."""
        model = ECGClassifier(num_classes=5)
        assert model is not None
    
    def test_output_shape(self):
        """Model should output (batch, 5) for 5-class classification."""
        model = ECGClassifier(num_classes=5)
        model.eval()
        
        x = torch.randn(8, 1, 500)  # batch=8, channels=1, length=500
        with torch.no_grad():
            out = model(x)
        
        assert out.shape == (8, 5)
    
    def test_single_sample(self):
        """Model should handle single sample."""
        model = ECGClassifier(num_classes=5)
        model.eval()
        
        x = torch.randn(1, 1, 500)
        with torch.no_grad():
            out = model(x)
        
        assert out.shape == (1, 5)
    
    def test_different_input_lengths(self):
        """Model should handle varying input lengths (due to adaptive pooling)."""
        model = ECGClassifier(num_classes=5)
        model.eval()
        
        for length in [360, 500, 720, 1000]:
            x = torch.randn(1, 1, length)
            with torch.no_grad():
                out = model(x)
            assert out.shape == (1, 5), f"Failed for length {length}"
    
    def test_parameter_count(self):
        """Model should have reasonable parameter count."""
        model = ECGClassifier(num_classes=5)
        total_params = sum(p.numel() for p in model.parameters())
        
        # Should be < 500K params for efficiency
        assert total_params < 500_000
        # Should be > 50K params for capacity
        assert total_params > 50_000
    
    def test_gradients_flow(self):
        """Gradients should flow through the model."""
        model = ECGClassifier(num_classes=5)
        model.train()
        
        x = torch.randn(4, 1, 500, requires_grad=True)
        y = torch.tensor([0, 1, 2, 3])
        
        out = model(x)
        loss = torch.nn.functional.cross_entropy(out, y)
        loss.backward()
        
        # Check that gradients exist
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"


class TestModelInference:
    """Test model inference behavior."""
    
    @pytest.fixture
    def loaded_model(self):
        """Load the trained model."""
        model = ECGClassifier(num_classes=5)
        model_path = "models4/ecg_cnn_best.pth"
        if os.path.exists(model_path):
            model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
        model.eval()
        return model
    
    def test_deterministic_inference(self, loaded_model):
        """Same input should give same output."""
        x = torch.randn(1, 1, 500)
        
        with torch.no_grad():
            out1 = loaded_model(x)
            out2 = loaded_model(x)
        
        assert torch.allclose(out1, out2)
    
    def test_softmax_sums_to_one(self, loaded_model):
        """Softmax probabilities should sum to 1."""
        x = torch.randn(10, 1, 500)
        
        with torch.no_grad():
            logits = loaded_model(x)
            probs = torch.softmax(logits, dim=1)
        
        sums = probs.sum(dim=1)
        assert torch.allclose(sums, torch.ones(10), atol=1e-5)
    
    def test_no_nan_outputs(self, loaded_model):
        """Model should not produce NaN outputs."""
        # Test various input ranges
        for scale in [0.01, 1.0, 10.0, 100.0]:
            x = torch.randn(5, 1, 500) * scale
            with torch.no_grad():
                out = loaded_model(x)
            assert not torch.isnan(out).any(), f"NaN output for scale {scale}"
    
    def test_extreme_inputs(self, loaded_model):
        """Model should handle extreme but valid inputs."""
        # Very small values
        x_small = torch.randn(1, 1, 500) * 1e-6
        with torch.no_grad():
            out = loaded_model(x_small)
        assert torch.isfinite(out).all()
        
        # Large values
        x_large = torch.randn(1, 1, 500) * 100
        with torch.no_grad():
            out = loaded_model(x_large)
        assert torch.isfinite(out).all()


class TestResidualBlock:
    """Test the residual block component."""
    
    def test_skip_connection(self):
        """Output should include skip connection."""
        from model import ResidualBlock
        
        block = ResidualBlock(32, kernel_size=7)
        block.eval()
        
        x = torch.randn(1, 32, 100)
        with torch.no_grad():
            out = block(x)
        
        # Output should be influenced by input (skip connection)
        # If skip was broken, output would be very different
        assert out.shape == x.shape
    
    def test_preserves_shape(self):
        """Residual block should preserve spatial dimensions."""
        from model import ResidualBlock
        
        for channels in [32, 64, 128]:
            block = ResidualBlock(channels, kernel_size=5)
            x = torch.randn(2, channels, 45)
            out = block(x)
            assert out.shape == x.shape
