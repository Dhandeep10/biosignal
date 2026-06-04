import mlflow
import os
from langgraph.graph import StateGraph, END

from agent.state import AgentState
from agent.nodes import signal_node, rag_node, synthesis_node, error_node

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("biosignal-copilot")

def route_after_signal(state: AgentState) -> str:
    if state.get("error"):
        return "error"

    pred = state.get("prediction", {})
    is_abnormal = bool(pred.get("is_abnormal", False))
    raw_class = str(pred.get("raw_class", "Unknown"))

    if is_abnormal or raw_class in {"APB", "PVC", "Fusion", "Paced"}:
        return "abnormal"
    return "normal"

def build_graph():
    g = StateGraph(AgentState)
    g.add_node("signal", signal_node)
    g.add_node("rag", rag_node)
    g.add_node("synthesis", synthesis_node)
    g.add_node("error_handler", error_node)

    g.set_entry_point("signal")

    g.add_conditional_edges(
        "signal",
        route_after_signal,
        {
            "error": "error_handler",
            "abnormal": "rag",
            "normal": "synthesis",
        },
    )

    g.add_edge("rag", "synthesis")
    g.add_edge("synthesis", END)
    g.add_edge("error_handler", END)

    return g.compile()

def run_pipeline(signal_data, patient_context=""):
    """Wraps graph execution in an MLflow run to trace metrics and prompts."""
    graph = build_graph()

    run = None
    try:
        run = mlflow.start_run()
        pipeline_result = graph.invoke({
            "signal_data": signal_data,
            "sample_rate": 360,
            "patient_context": patient_context,
            "prediction": {},
            "hrv_metrics": {},
            "node_log": [],
        })
        return pipeline_result
    finally:
        if run is not None:
            mlflow.end_run()

if __name__ == "__main__":
    import numpy as np

    dummy_signal = np.random.randn(1000).tolist()
    context = "72-year-old female, known hypertension, palpitations"

    demo_result = run_pipeline(signal_data=dummy_signal, patient_context=context)

    print("\n=== Node execution log ===")
    print(" -> ".join(demo_result.get("node_log", ["No logs found"])))
    print("\n=== Final Report ===")
    print(demo_result.get("final_report", "No report generated"))