# syntax=docker/dockerfile:1
FROM python:3.13-slim AS builder

WORKDIR /build

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN pip install --upgrade pip

COPY pyproject.toml ./
COPY app ./app
COPY eval ./eval
COPY scripts ./scripts

RUN pip install --prefix=/install .

FROM python:3.13-slim AS runtime

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/install/bin:$PATH" \
    PYTHONPATH="/app:/install/lib/python3.13/site-packages"

RUN useradd --create-home --shell /bin/bash appuser

COPY --from=builder /install /install
COPY app ./app
COPY eval ./eval
COPY scripts ./scripts
COPY data ./data
COPY models ./models

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import httpx; r=httpx.get('http://127.0.0.1:8000/health', timeout=3.0); assert r.status_code==200"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
