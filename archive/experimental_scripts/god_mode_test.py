import os
import sys
import time
import numpy as np
import requests
import torch
import psutil
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import classification_report

# =========================================================
# CONFIGURATION
# =========================================================
API_URL = "http://localhost:8000/api/predict"
HEALTH_URL = "http://localhost:8000/health"
MODEL_PATH = "models4/ecg_cnn_best.pth"
DATA_PATH_X = "data/processed2/X.npy"
DATA_PATH_Y = "data/processed2/y.npy"
CLASS_NAMES = ["Normal", "APB", "PVC", "Fusion", "Paced"]

class UI:
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    RESET = '\033[0m'
    BOLD = '\033[1m'

def print_header(title):
    print(f"\n{UI.CYAN}{UI.BOLD}{'='*65}")
    print(f" ⚙️  {title}")
    print(f"{'='*65}{UI.RESET}")

def pass_fail(cond, success, fail):
    if cond:
        print(f" {UI.GREEN}[✓] PASS:{UI.RESET} {success}")
        return True
    else:
        print(f" {UI.RED}[X] FAIL:{UI.RESET} {fail}")
        return False

# =========================================================
# SYNTHETIC DATA GENERATORS
# =========================================================
def gen_noise(): return np.random.randn(1000).tolist()
def gen_flatline(): return np.zeros(1000).tolist()
def gen_normal():
    t = np.linspace(0, 2.8, 1000)
    return (np.sin(2 * np.pi * 1.2 * t) + 0.5 * np.sin(2 * np.pi * 2.4 * t)).tolist()

# =========================================================
# PHASE 1: INFRASTRUCTURE & DOCKER HEALTH
# =========================================================
def audit_infrastructure():
    print_header("PHASE 1: INFRASTRUCTURE & MICROSERVICES")
    try:
        res = requests.get(HEALTH_URL, timeout=2)
        pass_fail(res.status_code == 200, "FastAPI backend is LIVE and responding.", "FastAPI returned bad status.")
    except Exception:
        pass_fail(False, "", "FastAPI is DEAD. Start Docker.")
        sys.exit(1)

# =========================================================
# PHASE 2: ML CORE (WEIGHTS, STATS, CALIBRATION)
# =========================================================
def audit_ml_core():
    print_header("PHASE 2: DEEP LEARNING CORE & CALIBRATION")
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    try:
        from model import ECGClassifier
    except ImportError:
        return pass_fail(False, "", "Could not import ECGClassifier.")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = ECGClassifier(num_classes=5).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f" ├─ VRAM Footprint: {total_params * 4 / 1024**2:.3f} MB ({total_params:,} parameters)")
    
    if not os.path.exists(DATA_PATH_X):
        return print(f" {UI.YELLOW}[!] Dataset missing. Skipping stats.{UI.RESET}")

    X = np.load(DATA_PATH_X).astype(np.float32)
    y = np.load(DATA_PATH_Y)
    idx = np.random.choice(len(X), min(2048, len(X)), replace=False)
    X_sample, y_sample = X[idx], y[idx]
    
    model.eval()
    all_confs, all_preds = [], []
    with torch.no_grad():
        X_tensor = torch.tensor(X_sample[:, np.newaxis, :]).to(device)
        probs = torch.softmax(model(X_tensor), dim=1).cpu().numpy()
        all_preds, all_confs = np.argmax(probs, axis=1), np.max(probs, axis=1)

    acc = np.mean(all_preds == y_sample)
    avg_conf = np.mean(all_confs)
    pass_fail(abs(acc - avg_conf) < 0.05, f"Model is Well-Calibrated (Acc: {acc*100:.1f}% | Conf: {avg_conf*100:.1f}%)", "Model is dangerously overconfident.")
    
    print(f"\n{UI.BOLD}--- BATCH CLASSIFICATION REPORT ---{UI.RESET}")
    print(classification_report(y_sample, all_preds, target_names=CLASS_NAMES, zero_division=0))

# =========================================================
# PHASE 3: DSP EDGE CASES & GUARDRAILS
# =========================================================
def audit_dsp_guardrails():
    print_header("PHASE 3: SIGNAL PREPROCESSING GUARDRAILS")
    
    # 1. Zero-Crossing Noise Test
    res = requests.post(API_URL, json={"signal": gen_noise(), "sample_rate": 360}).json()
    pass_fail(res.get("classification") == "Inconclusive", "Adversarial high-frequency noise physically rejected.", f"Failed: {res}")
    
    # 2. Flatline Division-by-Zero Test
    res = requests.post(API_URL, json={"signal": gen_flatline(), "sample_rate": 360}).json()
    pass_fail(res.get("classification") == "Inconclusive", "Absolute flatline mathematically rejected.", f"Failed: {res}")

    # 3. Clean Signal Pipeline
    res = requests.post(API_URL, json={"signal": gen_normal(), "sample_rate": 360}).json()
    pass_fail("confidence" in res and type(res["confidence"]) == float, "Clean signal passed schema and inference logic.", "Schema validation failed.")

# =========================================================
# PHASE 4: ASYNC CONCURRENCY & TAIL LATENCY
# =========================================================
def fetch_api(payload):
    start = time.perf_counter()
    requests.post(API_URL, json=payload)
    return (time.perf_counter() - start) * 1000

def audit_concurrency(requests_count=100, workers=10):
    print_header(f"PHASE 4: CONCURRENCY STRESS TEST ({requests_count} Requests / {workers} Threads)")
    payload = {"signal": gen_normal(), "sample_rate": 360}
    
    print(f" {UI.CYAN}[i] Bombarding server asynchronously...{UI.RESET}")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        latencies = list(executor.map(fetch_api, [payload] * requests_count))
        
    latencies = np.array(latencies)
    print(f" ├─ Min: {np.min(latencies):.2f} ms")
    print(f" ├─ P50: {np.percentile(latencies, 50):.2f} ms")
    print(f" ├─ P90: {np.percentile(latencies, 90):.2f} ms")
    
    p99 = np.percentile(latencies, 99)
    pass_fail(p99 < 50, f"P99 Tail Latency is exceptional ({p99:.2f} ms)", f"P99 Latency is too high ({p99:.2f} ms)")

# =========================================================
# PHASE 5: LANGGRAPH & RAG AGENT
# =========================================================
def audit_agent():
    print_header("PHASE 5: LANGGRAPH & LLM PIPELINE")
    try:
        from agent.graph import run_pipeline
    except ImportError:
        return pass_fail(False, "", "Could not import run_pipeline.")

    print(f" {UI.CYAN}[i] Executing Graph State Machine...{UI.RESET}")
    result = run_pipeline(gen_normal(), patient_context="Audit Runner")
    
    # 1. Graph State Machine Routing
    log = result.get("node_log", [])
    pass_fail("signal_node" in log and "synthesis_node" in log, f"Graph State routed correctly: {log}", "Routing failure.")
    
    # 2. Strict LLM Schema formatting
    report = result.get("final_report", "").lower()
    headers = ["clinical impression", "physiology", "next clinical steps"]
    missing = [h for h in headers if h not in report]
    
    if len(missing) == 0:
        pass_fail(True, "Llama 3.1 8B rigidly followed structural prompting.", "")
    else:
        pass_fail(False, "", f"LLM broke formatting schema. Missing: {missing}")

if __name__ == "__main__":
    os.system('cls' if os.name == 'nt' else 'clear')
    print(f"{UI.BOLD}{UI.CYAN}================================================================={UI.RESET}")
    print(f"{UI.BOLD} ⚕️  BIOSIGNAL OMEGA-LEVEL FULL STACK AUDIT SUITE{UI.RESET}")
    print(f"{UI.BOLD}{UI.CYAN}================================================================={UI.RESET}")
    
    audit_infrastructure()
    audit_ml_core()
    audit_dsp_guardrails()
    audit_concurrency()
    audit_agent()
    
    print(f"\n{UI.GREEN}{UI.BOLD} 🏁 OMEGA AUDIT COMPLETE. {UI.RESET}\n")