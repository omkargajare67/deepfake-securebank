# DeepFake SecureBank Backend Container (CPU-first, Python 3.12)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production \
    DEBUG=false \
    API_HOST=0.0.0.0 \
    API_PORT=8000

WORKDIR /app

COPY requirements.txt /app/requirements.txt
COPY requirements-ml.txt /app/requirements-ml.txt
RUN pip install --upgrade pip && pip install -r /app/requirements-ml.txt

COPY alembic.ini /app/alembic.ini
COPY ai /app/ai
COPY backend /app/backend

RUN groupadd --system securebank && \
    useradd --system --gid securebank --create-home securebank && \
    mkdir -p /app/storage/media /app/storage/temp /app/logs /app/models && \
    chown -R securebank:securebank /app

USER securebank

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

# Single worker intentionally configured because InMemoryRateLimiter is process-local.
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
