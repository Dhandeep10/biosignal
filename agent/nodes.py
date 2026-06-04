import os
import logging
import requests
import mlflow
from langchain_ollama import OllamaLLM

from rag.retriever import retrieve
from agent.state import AgentState
from agent.prompts import SYNTHESIS_PROMPT

logger = logging.getLogger(__name__)

API_BASE = os.getenv("BIOSIGNAL_API_BASE", "http://localhost:8000")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

llm = OllamaLLM(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0.1,
    num_predict=600,
)


def _build_fallback_report(state: AgentState, reason: str) -> str:
    """Deterministic clinical summary used when local LLM is unavailable."""
    pred = state.get("prediction", {})
    hrv = state.get("hrv_metrics", {}) or {}
    rag_chunks = state.get("rag_chunks", []) or []

    classification = pred.get("classification", "Inconclusive")
    raw_class = pred.get("raw_class", "Unknown")
    conf = float(pred.get("confidence", 0.0))
    hr = float(pred.get("heart_rate", 0.0))

    quality_flag = hrv.get("quality_flag", "unknown")
    mean_rr = hrv.get("mean_rr_ms", "n/a")
    sdnn = hrv.get("sdnn_ms", "n/a")
    rmssd = hrv.get("rmssd_ms", "n/a")
    pnn50 = hrv.get("pnn50_pct", "n/a")

    source_note = f"[{rag_chunks[0]['source']}]" if rag_chunks else "[no_external_source]"

    if classification == "Inconclusive" or conf < 0.75:
        impression = (
            f"The ECG output is uncertain ({classification}, confidence {conf:.1%}, raw class {raw_class}). "
            "Interpretation should be treated as preliminary and correlated with repeat tracing and clinical context."
        )
    else:
        impression = (
            f"Model output suggests {classification} (raw class {raw_class}) with confidence {conf:.1%}. "
            "This remains decision support and not a standalone diagnosis."
        )

    if hr <= 0:
        physiology = "Heart-rate estimation was not reliable from this segment."
    elif hr < 50:
        physiology = f"Estimated heart rate is {hr:.0f} bpm, which is bradycardic in adults."
    elif hr > 100:
        physiology = f"Estimated heart rate is {hr:.0f} bpm, which is tachycardic in adults."
    else:
        physiology = f"Estimated heart rate is {hr:.0f} bpm, within common resting adult range."

    evidence = (
        "Local narrative model was unavailable, so this section is generated from structured outputs only. "
        f"Use retrieved references when available {source_note}."
    )

    hrv_text = (
        f"mean_rr_ms={mean_rr}, sdnn_ms={sdnn}, rmssd_ms={rmssd}, pnn50_pct={pnn50}, "
        f"quality_flag={quality_flag}."
    )

    next_steps = (
        "Repeat ECG and correlate with symptoms/medications. Escalate urgently for chest pain, syncope, "
        "persistent severe dyspnea, sustained tachycardia, or severe bradycardia. "
        f"(Fallback mode reason: {reason})"
    )

    return (
        "Clinical Impression:\n"
        f"{impression}\n\n"
        "Physiology:\n"
        f"{physiology}\n\n"
        "Evidence-Based Insight:\n"
        f"{evidence}\n\n"
        "HRV Interpretation:\n"
        f"{hrv_text}\n\n"
        "Next Clinical Steps:\n"
        f"{next_steps}"
    )

def _safe_mlflow_log(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except Exception as exc:
        logger.debug("MLflow logging skipped: %s", exc)


def signal_node(state: AgentState) -> AgentState:
    """Hit API /predict and /api/tools/hrv and populate state."""
    state["node_log"] = state.get("node_log", []) + ["signal_node"]
    try:
        resp = requests.post(
            f"{API_BASE}/api/predict",
            json={"signal": state["signal_data"], "sample_rate": state.get("sample_rate", 360)},
            timeout=15,
        )
        resp.raise_for_status()
        state["prediction"] = resp.json()

        _safe_mlflow_log(mlflow.log_param, "signal_length", len(state["signal_data"]))
        _safe_mlflow_log(mlflow.log_metric, "confidence", state["prediction"].get("confidence", 0.0))
        _safe_mlflow_log(mlflow.log_param, "classification", state["prediction"].get("classification", "Unknown"))
        _safe_mlflow_log(mlflow.log_param, "raw_class", state["prediction"].get("raw_class", "Unknown"))
        _safe_mlflow_log(mlflow.log_param, "is_abnormal", state["prediction"].get("is_abnormal", False))

        hrv_resp = requests.post(
            f"{API_BASE}/api/tools/hrv",
            json={"signal": state["signal_data"], "sample_rate": state.get("sample_rate", 360)},
            timeout=15,
        )
        state["hrv_metrics"] = hrv_resp.json() if hrv_resp.status_code == 200 else {}

    except requests.exceptions.ConnectionError:
        state["error"] = "Signal analysis service is offline"
    except Exception as e:
        state["error"] = f"Signal node failed: {e}"
    return state


def rag_node(state: AgentState) -> AgentState:
    state["node_log"] = state.get("node_log", []) + ["rag_node"]
    try:
        pred = state.get("prediction", {})
        raw_cls = pred.get("raw_class", "unknown")
        cls = pred.get("classification", "unknown")
        target_cls = raw_cls if raw_cls not in {"Unknown", "Inconclusive"} else cls
        hr = pred.get("heart_rate", 0)

        query = (
            f"ECG diagnostic criteria, differential diagnosis, and management guidance for {target_cls}. "
            f"Observed heart rate approximately {hr:.0f} bpm. Include red flags and escalation criteria."
        )

        state["rag_query"] = query
        state["rag_chunks"] = retrieve(query, classification=target_cls, k=4)

        _safe_mlflow_log(mlflow.log_param, "rag_query", state["rag_query"])
        _safe_mlflow_log(mlflow.log_param, "rag_chunks_count", len(state["rag_chunks"]))
        sources = [c["source"] for c in state["rag_chunks"]]
        _safe_mlflow_log(mlflow.log_param, "rag_sources", str(sources))

    except Exception:
        state["rag_chunks"] = []
        # RAG failure should degrade gracefully rather than aborting synthesis.
    return state

def synthesis_node(state: AgentState) -> AgentState:
    """Generate a clinically cautious report from accumulated state."""
    state["node_log"] = state.get("node_log", []) + ["synthesis_node"]
    try:
        prompt = SYNTHESIS_PROMPT.format(
            classification=state["prediction"].get("classification", "Unknown"),
            confidence=state["prediction"].get("confidence", 0),
            heart_rate=state["prediction"].get("heart_rate", 0),
            hrv=state.get("hrv_metrics", {}),
            patient_context=state.get("patient_context", "No context provided"),
            # rag_chunks="\n\n".join(
            #     f"[Source: {c['source']}]\n{c['content']}"
            #     for c in state.get("rag_chunks", [])
            # ) or "No literature retrieved.",
            rag_chunks="\n\n".join(
                f"[Source: {c['source']}]\n{c['content']}"
                for c in (state.get("rag_chunks") or [])
            ) or "No literature retrieved.",
        )

        _safe_mlflow_log(mlflow.log_text, prompt, "synthesis_prompt.txt")

        response = llm.invoke(prompt)
        content = response.strip() if isinstance(response, str) else str(response).strip()

        if not content:
            state["final_report"] = (
                "Clinical report unavailable: local LLM returned an empty response. "
                "Please review the API metrics and repeat acquisition if clinically indicated."
            )
        else:
            state["final_report"] = content

        _safe_mlflow_log(mlflow.log_text, state["final_report"], "final_report.txt")
        _safe_mlflow_log(mlflow.log_param, "nodes_visited", " -> ".join(state["node_log"]))

    except requests.exceptions.ReadTimeout:
        state["final_report"] = _build_fallback_report(state, "llm_timeout")
    except requests.exceptions.ConnectionError:
        state["final_report"] = _build_fallback_report(state, "llm_connection_refused")
    except Exception as e:
        state["final_report"] = _build_fallback_report(state, f"llm_error:{type(e).__name__}")

    return state


def error_node(state: AgentState) -> AgentState:
    """Graceful error output when upstream nodes fail."""
    state["node_log"] = state.get("node_log", []) + ["error_node"]
    state["final_report"] = (
        "Analysis could not be completed: "
        f"{state.get('error', 'Unknown error')}. "
        "Please verify the signal-analysis service and re-run with a clean ECG segment."
    )
    return state