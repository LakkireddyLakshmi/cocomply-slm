FROM python:3.11-slim

ENV CMAKE_ARGS="-DGGML_NATIVE=OFF" \
    COCOMPLY_MODEL=/models/cocomply-q4_k_m.gguf \
    COCOMPLY_CORPUS=/data/corpus.jsonl \
    COCOMPLY_WEB=/app/web/index.html \
    COCOMPLY_THREADS=4 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml requirements-serving.txt ./
COPY src ./src
COPY web ./web
RUN pip install --no-cache-dir . \
    && pip install --no-cache-dir -r requirements-serving.txt

EXPOSE 8000
CMD ["uvicorn", "cocomply_slm.serve:app", "--host", "0.0.0.0", "--port", "8000"]
