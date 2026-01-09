FROM python:3.10-slim as builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --user --no-cache-dir -r requirements.txt

FROM python:3.10-slim

WORKDIR /app

COPY --from=builder /root/.local /root/.local

COPY . .

ENV PATH=/root/.local/bin:$PATH

ENV TRANSFORMERS_CACHE=/tmp/transformers_cache
ENV HF_HOME=/tmp/huggingface

RUN python -c "from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer; \
    print('Downloading M2M100 model...'); \
    M2M100Tokenizer.from_pretrained('facebook/m2m100_418M'); \
    M2M100ForConditionalGeneration.from_pretrained('facebook/m2m100_418M'); \
    print('Model download complete!')"

RUN pip cache purge && \
    rm -rf /tmp/* /var/tmp/* /root/.cache && \
    find /root/.local -type d -name __pycache__ -exec rm -r {} + || true

EXPOSE 6060

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 600 app:app"]
