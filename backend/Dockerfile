FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System libraries needed for Pillow, OpenCV headless, and psycopg
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/backend/requirements.txt

# Copy research modules, frozen artifacts, configs, and backend app
COPY src /app/src
COPY models /app/models
COPY experiments /app/experiments
COPY reports /app/reports
COPY data/processed /app/data/processed
COPY data/splits /app/data/splits
COPY configs /app/configs
COPY backend /app/backend

RUN mkdir -p /app/backend/storage/uploads /app/backend/storage/reports

EXPOSE 8000

CMD ["sh", "-c", "cd /app/backend && alembic upgrade head && cd /app && uvicorn backend.app.main:app --host 0.0.0.0 --port 8000"]
