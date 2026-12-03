# Local Setup & Docker Execution Guide

## Option 1: Docker Compose (PostgreSQL + FastAPI + Next.js)

1. Copy `.env.example` to `.env` and update database credentials if needed:
   ```bash
   cp .env.example .env
   ```
2. Build and start all services:
   ```bash
   docker compose up --build
   ```
3. Access the application:
   - Frontend UI: `http://localhost:3000`
   - FastAPI Swagger Docs: `http://localhost:8000/docs`
   - Readiness Probe: `http://localhost:8000/ready`

---

## Option 2: Local Development (Without Docker)

### 1. Backend (FastAPI + Python 3.11)
```powershell
.\venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt

# Optional: configure PostgreSQL via DATABASE_URL, otherwise defaults to SQLite (./backend_app.db)
# $env:DATABASE_URL="postgresql+psycopg://phishguard:password@localhost:5432/phishing_detection"

# Run Alembic migrations (when targeting PostgreSQL or custom DB)
cd backend
..\venv\Scripts\python.exe -m alembic upgrade head
cd ..

# Start FastAPI server
.\venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --port 8000
```

### 2. Frontend (Next.js)
```bash
cd frontend
cp .env.example .env.local
npm install
npm run dev
```
Open `http://localhost:3000`.

### 3. Running Tests
```powershell
# Existing research regression suite (255 tests)
.\venv\Scripts\python.exe -m pytest tests\ -q

# Unified inference, scientific regression, and FastAPI integration tests
.\venv\Scripts\python.exe -m pytest backend\tests\ -v
```

```bash
# Frontend checks
cd frontend
npm run typecheck
npm run lint
npm run build
```
