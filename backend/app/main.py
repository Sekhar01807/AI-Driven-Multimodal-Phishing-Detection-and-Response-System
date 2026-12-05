"""
FastAPI application factory and lifespan lifecycle management.
"""

from __future__ import annotations

import logging
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

# Ensure repository root is importable for `src.*` research modules
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.app.api.routes import api_router, root_router
from backend.app.core.config import Settings, get_settings
from backend.app.database.session import Base, build_engine, build_session_factory
from backend.app.inference.predictor import UnifiedPhishingPredictor
from backend.app.inference.registry import ModelRegistry
import backend.app.models.entities  # noqa: F401 - register ORM models
from backend.app.repositories.analysis_repo import AnalysisRepository
from backend.app.security.rate_limit import SlidingWindowRateLimiter
from backend.app.services.analysis_service import AnalysisService
from backend.app.services.research_data import ResearchDataService

logger = logging.getLogger("backend.app")


def create_app(settings_override: Optional[Settings] = None) -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    settings = settings_override or get_settings()

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-8s [%(name)s] %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Ensure storage directories exist
        settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        settings.generated_reports_dir.mkdir(parents=True, exist_ok=True)

        # Initialize database engine & tables (safe idempotent create_all for dev/SQLite)
        engine = build_engine(settings)
        session_factory = build_session_factory(engine)
        try:
            Base.metadata.create_all(bind=engine)
        except Exception as exc:
            logger.error("Database initialization failed: %s", exc)

        # Load frozen research ML models once at startup
        registry = ModelRegistry.load(settings)
        predictor = UnifiedPhishingPredictor(registry)
        analysis_service = AnalysisService(settings=settings, predictor=predictor)
        research_service = ResearchDataService(settings=settings)

        # Sync loaded model provenance to DB if database is reachable
        try:
            with session_factory() as session:
                AnalysisRepository(session).sync_model_versions(registry.metadata)
        except Exception as exc:
            logger.warning("Could not sync model_versions at startup: %s", exc)

        app.state.settings = settings
        app.state.engine = engine
        app.state.session_factory = session_factory
        app.state.registry = registry
        app.state.predictor = predictor
        app.state.analysis_service = analysis_service
        app.state.research_service = research_service
        app.state.analyze_limiter = SlidingWindowRateLimiter(
            max_requests=settings.analyze_rate_limit_per_minute,
            window_seconds=60,
        )

        yield
        engine.dispose()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "FastAPI interface for the AI-Driven Multimodal Phishing Detection "
            "and Response System (URL XGBoost + HTML RF + Visual RF + Weighted Late Fusion)."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    @app.exception_handler(SQLAlchemyError)
    async def handle_db_error(request: Request, exc: SQLAlchemyError):
        logger.error("Database error on %s: %s", request.url.path, exc)
        return JSONResponse(
            status_code=503,
            content={"detail": "Database service temporarily unavailable."},
        )

    app.include_router(root_router)
    app.include_router(api_router, prefix=settings.api_prefix)
    return app


app = create_app()
