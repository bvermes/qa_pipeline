FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
COPY data ./data
COPY scripts ./scripts

RUN python -m pip install --upgrade pip && \
    pip install .

EXPOSE 8000 8501

CMD ["uvicorn", "qa_pipeline.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
