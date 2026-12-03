"""
SQLAlchemy engine, session factory, and health check utilities.
Supports PostgreSQL (primary production dialect) and SQLite (offline test/dev fallback).
"""

from __future__ import annotations

from typing import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.app.core.config import Settings


class Base(DeclarativeBase):
    """Declarative base for application ORM models."""


def build_engine(settings: Settings) -> Engine:
    """Create a configured SQLAlchemy engine."""
    connect_args = {}
    if settings.database_url.startswith("sqlite"):
        connect_args = {"check_same_thread": False}

    return create_engine(
        settings.database_url,
        pool_pre_ping=True,
        connect_args=connect_args,
    )


def build_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create an expire_on_commit=False session maker."""
    return sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )


def check_database_health(engine: Engine) -> tuple[bool, str | None]:
    """Verify database connectivity via a lightweight SELECT 1 probe."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, None
    except Exception as exc:
        return False, str(exc)


def get_db_session_generator(session_factory: sessionmaker[Session]) -> Generator[Session, None, None]:
    """Yield a transactional SQLAlchemy session."""
    session = session_factory()
    try:
        yield session
    finally:
        session.close()
