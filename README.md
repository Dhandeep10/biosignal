# BioSignal Copilot

BioSignal Copilot is an end-to-end ECG analysis prototype that combines:

- 1D CNN arrhythmia classification
- FastAPI model-serving boundary
- RAG retrieval from cardiology references
- LangGraph orchestration for report generation
- Streamlit demo frontend

It is designed for decision support and engineering research, not standalone diagnosis.

## Clinical Safety Position

- This system is not a medical device and is not for autonomous clinical decisions.
- All outputs require clinician review and correlation with full patient context.
- Inconclusive outputs should trigger repeat acquisition and/or additional evaluation.
- Urgent symptoms (chest pain, syncope, unstable vitals, sustained tachy/brady) should be escalated immediately regardless of model output.

## Architecture

1. Signal input arrives at FastAPI (`/api/predict`).
2. DSP guardrails normalize signal, reject invalid/noisy segments, detect R peaks.
3. CNN predicts arrhythmia class and confidence.
4. API returns both `classification` (possibly Inconclusive) and `raw_class` (model head output).
5. LangGraph routes abnormal/suspected-abnormal cases to RAG retrieval before synthesis.
6. Local LLM creates a structured, cautionary report with source citations.

## Current Class Set

- Normal
- APB
- PVC
- Fusion (mapped to Inconclusive display class)
- Paced

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Start services:

```bash
docker compose up -d
```

3. Run UI:

```bash
streamlit run frontend/app.py
```

4. Optional local API run (without Docker):

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

## Validation Commands

- API smoke test:

```bash
python test_api.py
```

- Evaluate fold models (defaults to `data/processed2` + `models4`):

```bash
python evaluate.py
```

- Evaluate alternative dirs:

```bash
python evaluate.py --data-dir data/processed2 --model-dir models4
```

## Important Environment Variables

- `BIOSIGNAL_MODEL_PATH` (default: `models4/ecg_cnn_best.pth`)
- `BIOSIGNAL_CONFIDENCE_THRESHOLD` (default: `0.75`)
- `BIOSIGNAL_MAX_ZERO_CROSSINGS` (default: `150`)
- `BIOSIGNAL_API_BASE` (default: `http://localhost:8000`)
- `OLLAMA_BASE_URL` (default: `http://localhost:11434`)
- `MLFLOW_TRACKING_URI` (default: `http://127.0.0.1:5001`)
- `BIOSIGNAL_EMBEDDING_DEVICE` (default: `cpu`)

## Notes on Clinical Strength

This repository focuses on clinically safer engineering behavior:

- conservative abstention for uncertain outputs
- explicit separation of `raw_class` vs displayed `classification`
- structured report prompts with uncertainty constraints
- reproducible patient-level evaluation scripts

For real-world deployment, additional requirements remain mandatory:

- prospective validation on local populations
- calibration and subgroup performance audits
- formal regulatory and quality-system processes