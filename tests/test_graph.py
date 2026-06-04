# tests/test_graph.py — Tests for LangGraph agent pipeline
import pytest
import numpy as np

mlflow = pytest.importorskip("mlflow", reason="mlflow not installed")


class TestGraphRouting:
    """Test the graph routing logic."""
    
    def test_route_normal_skips_rag(self):
        """Normal classification should skip RAG node."""
        from agent.graph import route_after_signal
        
        state = {
            "prediction": {
                "classification": "Normal",
                "raw_class": "Normal",
                "is_abnormal": False,
            },
            "error": None,
        }
        
        route = route_after_signal(state)
        assert route == "normal"
    
    def test_route_abnormal_goes_to_rag(self):
        """Abnormal classification should go to RAG node."""
        from agent.graph import route_after_signal
        
        for abnormal_class in ["APB", "PVC", "Fusion", "Paced"]:
            state = {
                "prediction": {
                    "classification": abnormal_class,
                    "raw_class": abnormal_class,
                    "is_abnormal": True,
                },
                "error": None,
            }
            
            route = route_after_signal(state)
            assert route == "abnormal", f"Failed for {abnormal_class}"
    
    def test_route_error_goes_to_handler(self):
        """Error state should route to error handler."""
        from agent.graph import route_after_signal
        
        state = {
            "prediction": {},
            "error": "Some error occurred",
        }
        
        route = route_after_signal(state)
        assert route == "error"
    
    def test_inconclusive_with_abnormal_flag(self):
        """Inconclusive but is_abnormal=True should go to RAG."""
        from agent.graph import route_after_signal
        
        state = {
            "prediction": {
                "classification": "Inconclusive",
                "raw_class": "PVC",
                "is_abnormal": True,
            },
            "error": None,
        }
        
        route = route_after_signal(state)
        assert route == "abnormal"


class TestAgentState:
    """Test the AgentState structure."""
    
    def test_state_has_required_fields(self):
        """AgentState should have all required fields."""
        from agent.state import AgentState
        
        # TypedDict fields
        required_fields = [
            "signal_data",
            "sample_rate",
            "patient_context",
            "prediction",
            "hrv_metrics",
            "rag_query",
            "rag_chunks",
            "final_report",
            "error",
            "node_log",
        ]
        
        annotations = AgentState.__annotations__
        for field in required_fields:
            assert field in annotations, f"Missing field: {field}"


class TestFallbackReport:
    """Test the fallback report generation."""
    
    def test_fallback_generates_report(self):
        """Fallback should generate structured report when LLM fails."""
        from agent.nodes import _build_fallback_report
        
        state = {
            "prediction": {
                "classification": "PVC",
                "raw_class": "PVC",
                "confidence": 0.85,
                "heart_rate": 75.0,
            },
            "hrv_metrics": {
                "quality_flag": "ok",
                "mean_rr_ms": 800,
                "sdnn_ms": 50,
                "rmssd_ms": 40,
                "pnn50_pct": 10,
            },
            "rag_chunks": [{"source": "test.pdf", "content": "test content"}],
        }
        
        report = _build_fallback_report(state, "test_reason")
        
        # Should contain key sections
        assert "Clinical Impression" in report
        assert "Physiology" in report
        assert "Next Clinical Steps" in report
    
    def test_fallback_handles_missing_data(self):
        """Fallback should handle missing optional data."""
        from agent.nodes import _build_fallback_report
        
        state = {
            "prediction": {},
            "hrv_metrics": None,
            "rag_chunks": None,
        }
        
        report = _build_fallback_report(state, "missing_data")
        assert isinstance(report, str)
        assert len(report) > 0


class TestGraphExecution:
    """Integration tests for full graph execution."""
    
    @pytest.fixture
    def mock_signal(self):
        """Generate a mock signal for testing."""
        np.random.seed(42)
        return np.random.randn(1000).tolist()
    
    def test_graph_builds(self):
        """Graph should build without errors."""
        from agent.graph import build_graph
        
        graph = build_graph()
        assert graph is not None
    
    def test_graph_node_order(self):
        """Graph should have correct node structure."""
        from agent.graph import build_graph
        
        graph = build_graph()
        
        # Check that nodes exist
        assert "signal" in str(graph)
        assert "synthesis" in str(graph)
