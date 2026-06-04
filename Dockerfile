# Dockerfile
FROM python:3.11-slim
 
WORKDIR /app
 
# Install system deps required for scipy
RUN apt-get update && apt-get install -y \
    gcc g++ libgomp1 && \
    rm -rf /var/lib/apt/lists/*
 
COPY requirements_api.txt .
RUN pip install --no-cache-dir -r requirements_api.txt
 
# Note: torch in container uses CPU (no Metal in Docker)
# This is fine for inference — the trained model loads on CPU
 
COPY api/      ./api/
COPY model.py  .
COPY models4/  ./models4/
 
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]