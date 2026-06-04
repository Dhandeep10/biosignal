# test_normal.py  — put this in your project root
import wfdb
import numpy as np
from scipy.signal import butter, filtfilt
from agent.graph import build_graph

def bandpass_filter(signal, fs=360):
    nyq = fs / 2
    b, a = butter(4, [0.5/nyq, 50.0/nyq], btype="band")
    return filtfilt(b, a, signal)

# Record 100 is predominantly Normal beats
record = wfdb.rdrecord("data/raw/100")
signal = record.p_signal[:, 0]
signal = bandpass_filter(signal)
signal = (signal - signal.mean()) / (signal.std() + 1e-8)

# Take 360 samples from the middle of the record (well away from edges)
mid = len(signal) // 2
window = signal[mid : mid + 600].tolist()

graph = build_graph()
result = graph.invoke({
    "signal_data":     window,
    "sample_rate":     360,
    "patient_context": "Test — normal sinus rhythm",
    "prediction":      {},
    "hrv_metrics":     {},
    "node_log":        [],
})

print("Node log:", " -> ".join(result["node_log"]))
print("Classification:", result["prediction"].get("classification"))

# This line is your pass/fail gate
assert "rag_node" not in result["node_log"], "FAIL — rag_node should be skipped for Normal"
print("PASS — rag_node correctly skipped")