# frontend/app.py
import streamlit as st
import numpy as np
import sys
import os

# Ensure the app can find the 'agent' module in the root directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from agent.graph import run_pipeline
 
st.set_page_config(page_title="BioSignal Copilot", page_icon="❤️", layout="centered")
st.title("BioSignal Copilot")
st.caption("ECG arrhythmia analysis powered by CNN + RAG + LangGraph")
st.warning("For decision support only. Not a standalone diagnosis. Correlate with full clinical context.")
 
st.divider()
 
context = st.text_input(
    "Patient context (optional)",
    placeholder="e.g. 65-year-old male, hypertension, palpitations",
)
 
uploaded = st.file_uploader("Upload ECG signal (.npy file)", type=["npy"])
 
if uploaded is not None:
    # --- FIX: Use the correct variable name 'uploaded' ---
    signal = np.load(uploaded)

    # --- FIX: Enforce exactly 500 samples for the CNN ---
    # if len(signal) > 500:
    #     signal = signal[:500]
    #     st.caption("Note: Signal truncated to 500 samples for model compatibility.")
    # elif len(signal) < 500:
    #     signal = np.pad(signal, (0, 500 - len(signal)), 'constant')
    #     st.caption("Note: Signal padded to 500 samples for model compatibility.")

    st.write(f"Signal loaded: {len(signal)} samples")
 
    if st.button("Analyse ECG", type="primary"):
        with st.spinner("Running analysis pipeline..."):
            # The agent expects a list, so convert the truncated/padded numpy array to a list
            result = run_pipeline(signal.tolist(), patient_context=context)
 
        pred = result.get("prediction", {})
        
        # Display key metrics in columns
        col1, col2, col3 = st.columns(3)
        col1.metric("Classification", pred.get("classification", "—"))
        col2.metric("Confidence",     f'{pred.get("confidence", 0):.1%}')
        col3.metric("Heart Rate",     f'{pred.get("heart_rate", 0):.0f} bpm')
        st.caption(f"Model raw class: {pred.get('raw_class', 'Unknown')}")
 
        st.divider()
        st.subheader("Clinical Report")
        st.write(result.get("final_report", "No report generated."))
 
        # Debugging / Traceability expanders
        with st.expander("Pipeline execution log"):
            st.code(" -> ".join(result.get("node_log", [])))
 
        if result.get("rag_chunks"):
            with st.expander("Retrieved medical literature"):
                for chunk in result["rag_chunks"]:
                    st.caption(f"Source: {chunk['source']}")
                    st.write(chunk["content"])
                    st.divider()