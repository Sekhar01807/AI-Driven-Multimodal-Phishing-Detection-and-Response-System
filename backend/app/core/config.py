"""
Application configuration using Pydantic Settings.
Resolves repository paths cleanly without mutating research artifacts.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_project_root() -> Path:
    """Resolve repository root from backend/app/core/config.py."""
    return Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AI-Driven Multimodal Phishing Detection & Response System"
    app_version: str = "1.0.0"
    api_prefix: str = "/api/v1"
    environment: str = "development"
    log_level: str = "INFO"

    # Root paths
    project_root: Path = Field(default_factory=_default_project_root)

    # Database: PostgreSQL in production/Docker; local SQLite fallback for offline tests/dev
    database_url: str = Field(
        default="sqlite:///./backend_app.db",
        description="SQLAlchemy database URI (PostgreSQL recommended in deployment).",
    )

    # CORS
    cors_origins: List[str] = Field(
        default=["http://localhost:3000", "http://127.0.0.1:3000"],
    )

    # Upload & input validation limits
    max_url_length: int = 2048
    max_html_upload_bytes: int = 2 * 1024 * 1024  # 2 MB
    max_image_upload_bytes: int = 10 * 1024 * 1024  # 10 MB
    analyze_rate_limit_per_minute: int = Field(
        default=30,
        ge=0,
        description="Max POST /api/v1/analyze requests per IP per minute (0 disables).",
    )
    analyst_api_key: Optional[str] = Field(
        default=None,
        description="Optional token required via X-Analyst-Key header for PATCH /review-queue.",
    )
    app_storage_dir: Path | None = None

    # Frozen baseline model versions & parameters (verified against Phase 4-8 artifacts)
    baseline_model_version: str = "mmllm-baseline-v1.0"
    url_threshold: float = 0.55
    html_threshold: float = 0.37
    visual_threshold: float = 0.40
    late_fusion_threshold: float = 0.38999999999999996
    late_fusion_weights: Dict[str, float] = Field(
        default={"url": 0.45, "html": 0.25, "visual": 0.30},
    )

    # Explainability background parameters (match Phase 7 script)
    shap_background_samples: int = 100
    shap_random_state: int = 42
    shap_top_k: int = 10

    @property
    def models_dir(self) -> Path:
        return self.project_root / "models"

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def experiments_dir(self) -> Path:
        return self.project_root / "experiments"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "reports"

    @property
    def storage_root(self) -> Path:
        if self.app_storage_dir is not None:
            return self.app_storage_dir
        return self.project_root / "backend" / "storage"

    @property
    def uploads_dir(self) -> Path:
        return self.storage_root / "uploads"

    @property
    def generated_reports_dir(self) -> Path:
        return self.storage_root / "reports"

    @property
    def url_model_path(self) -> Path:
        return self.models_dir / "url" / "mmllm_xgboost.joblib"

    @property
    def html_model_path(self) -> Path:
        return self.models_dir / "html" / "mmllm_random_forest.joblib"

    @property
    def visual_model_path(self) -> Path:
        return self.models_dir / "vision" / "mmllm_random_forest.joblib"

    @property
    def early_fusion_model_path(self) -> Path:
        return self.models_dir / "fusion" / "early_fusion_random_forest.joblib"

    @property
    def policy_config_path(self) -> Path:
        return self.experiments_dir / "risk_policy" / "policy_configuration.json"

    @property
    def mmllm_train_split_path(self) -> Path:
        return self.data_dir / "splits" / "mmllm" / "train.csv"

    @property
    def mmllm_url_features_path(self) -> Path:
        return self.data_dir / "processed" / "url_features_mmllm.csv"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
