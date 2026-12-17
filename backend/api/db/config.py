# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Database configuration with environment-based connection settings.

This module provides an abstracted database interface that can be easily
swapped between local development (PostgreSQL container) and cloud providers.
"""

import os
from functools import lru_cache
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)


def get_database_url() -> str:
    """Get database URL from environment.
    
    For local development: postgresql+asyncpg://aevom:password@postgres:5432/aevom
    For cloud deployment: Set DATABASE_URL environment variable to cloud provider's URL
    
    Returns:
        Database connection URL for SQLAlchemy async engine.
    """
    return os.environ.get(
        "DATABASE_URL",
        "postgresql+asyncpg://aevom:aevom_dev_password@postgres:5432/aevom"
    )


@lru_cache()
def get_async_engine() -> AsyncEngine:
    """Create and cache the async database engine.
    
    Uses LRU cache to ensure single engine instance across the application.
    """
    return create_async_engine(
        get_database_url(),
        echo=os.environ.get("DB_ECHO", "false").lower() == "true",
        pool_pre_ping=True,  # Verify connections before use
        pool_size=5,
        max_overflow=10,
    )


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Get async session factory."""
    return async_sessionmaker(
        bind=get_async_engine(),
        class_=AsyncSession,
        expire_on_commit=False,
    )


async def get_async_session() -> AsyncGenerator[AsyncSession, None]:
    """Dependency for FastAPI to get database sessions.
    
    Usage:
        @app.get("/example")
        async def example(session: AsyncSession = Depends(get_async_session)):
            ...
    """
    session_factory = get_session_factory()
    async with session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


def reset_ephemeral_on_start() -> bool:
    """Whether each API process clears the ephemeral tables when it starts.

    True (the old behaviour) is unsafe once the API runs more than one
    process: every new replica would wipe every session. Deployments set it
    false and run ``python -m api.db.reset`` once per deploy instead (the
    Makefile's start targets, the Helm pre-upgrade hook).
    """
    return os.environ.get("AEVOM_RESET_EPHEMERAL_ON_START", "true").strip().lower() in ("1", "true", "yes")


def ephemeral_tables():
    """Tables whose rows live only as long as the deployment's sessions.

    Conversations, turns, messages, findings and candidates share the artifacts'
    lifecycle by necessity, not convenience: they name artifact references or
    session-scoped candidates, so keeping them after a reset would leave the
    model reading about data it can no longer load. Child tables first --
    foreign keys point the other way.
    """
    from .models import (
        Candidate,
        Conversation,
        ConversationCompaction,
        ConversationSummaryNode,
        DataArtifact,
        Finding,
        Job,
        Message,
        Turn,
    )

    return (
        Job.__table__,
        DataArtifact.__table__,
        Candidate.__table__,
        Message.__table__,
        Turn.__table__,
        Finding.__table__,
        ConversationSummaryNode.__table__,
        ConversationCompaction.__table__,
        Conversation.__table__,
    )


async def drop_ephemeral_tables() -> None:
    """Drop the ephemeral tables; ensure_schema() recreates them."""
    import logging

    logger = logging.getLogger(__name__)
    async with get_async_engine().begin() as conn:
        logger.info("Dropping ephemeral tables...")
        for table in ephemeral_tables():
            await conn.run_sync(lambda sync_conn, t=table: t.drop(sync_conn, checkfirst=True))


def _schema_drift(sync_conn) -> list[str]:
    """Model columns missing from any existing database table (durable or ephemeral)."""
    from sqlalchemy import inspect
    from .models import Base

    inspector = inspect(sync_conn)
    missing = []
    for table in Base.metadata.sorted_tables:
        if not inspector.has_table(table.name):
            continue
        present = {column["name"] for column in inspector.get_columns(table.name)}
        missing += [f"{table.name}.{column.name}" for column in table.columns if column.name not in present]
    return missing


# Fixed PostgreSQL transaction advisory lock key so concurrent API replicas
# starting simultaneously serialize DDL and Alembic version stamping cleanly.
_SCHEMA_INIT_ADVISORY_LOCK_ID = 704_219_001


def _alembic_config():
    """Build an Alembic Config anchored to ``backend/api/alembic`` regardless of cwd."""
    from pathlib import Path
    from alembic.config import Config

    api_dir = Path(__file__).resolve().parents[1]
    cfg = Config(str(api_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(api_dir / "alembic"))
    cfg.attributes["configure_logger"] = False
    return cfg


def _run_alembic_upgrade_head(sync_conn) -> None:
    """Upgrade the schema on ``sync_conn`` to Alembic ``head``."""
    from alembic import command

    cfg = _alembic_config()
    cfg.attributes["connection"] = sync_conn
    command.upgrade(cfg, "head")


async def ensure_schema() -> None:
    """Create missing tables, run durable Alembic migrations, and check for drift.

    Safe to run in every API process and in the Helm ``pre-upgrade`` reset job.
    On PostgreSQL:
    1. Acquires a transaction-scoped advisory lock so concurrent replicas cannot
       race on ``CREATE TABLE`` or ``alembic_version``.
    2. Ensures ``jobstatus`` enum values exist before recreating ``jobs``.
    3. Creates any missing tables (including freshly dropped ephemeral tables)
       via ``Base.metadata.create_all``.
    4. Runs ``alembic upgrade head`` so durable tables (such as
       ``training_queries``) gain new columns/indexes on upgrade and
       ``alembic_version`` stays stamped at ``head``.
    5. Ensures the ``pg_trgm`` extension and ``ix_findings_summary_trgm`` index
       exist (recreated whenever ``findings`` was reset).
    """
    import logging
    from sqlalchemy import text
    from .models import Base

    logger = logging.getLogger(__name__)

    async with get_async_engine().begin() as conn:
        if conn.dialect.name == "postgresql":
            await conn.execute(
                text("SELECT pg_advisory_xact_lock(:lock_id)"),
                {"lock_id": _SCHEMA_INIT_ADVISORY_LOCK_ID},
            )

            # Dropping the jobs table leaves its enum type behind, and create_all
            # does not add labels to an existing type. SQLAlchemy stores names.
            type_exists = (
                await conn.execute(
                    text("SELECT 1 FROM pg_type WHERE typname = 'jobstatus'")
                )
            ).scalar()
            if type_exists:
                from .models import JobStatus

                for status in JobStatus:
                    await conn.execute(
                        text(f"ALTER TYPE jobstatus ADD VALUE IF NOT EXISTS '{status.name}'")
                    )

        logger.info("Creating tables (if not exist)...")
        await conn.run_sync(Base.metadata.create_all)

        if conn.dialect.name == "postgresql":
            logger.info("Running Alembic migrations to head...")
            await conn.run_sync(_run_alembic_upgrade_head)

            # Fuzzy session-history search. Also carried by migration 0006, but
            # the findings table is recreated on every reset while alembic_version
            # stays at head, so the index has to be ensured here too. Wrapped in
            # a savepoint so a privilege error on CREATE EXTENSION does not abort
            # the enclosing transaction.
            try:
                async with conn.begin_nested():
                    await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
                    await conn.execute(
                        text(
                            "CREATE INDEX IF NOT EXISTS ix_findings_summary_trgm "
                            "ON findings USING gin (summary gin_trgm_ops)"
                        )
                    )
                    await conn.execute(
                        text(
                            "CREATE INDEX IF NOT EXISTS ix_summary_nodes_content_trgm "
                            "ON conversation_summary_nodes USING gin (content gin_trgm_ops)"
                        )
                    )
                    await conn.execute(
                        text(
                            "CREATE INDEX IF NOT EXISTS ix_messages_content_trgm "
                            "ON messages USING gin (content gin_trgm_ops)"
                        )
                    )
            except Exception as exc:
                logger.warning(
                    f"Could not enable pg_trgm ({exc}); session-history search "
                    f"will match substrings only."
                )

        missing = await conn.run_sync(_schema_drift)
        if missing:
            logger.error(
                "Database tables are missing columns the code expects (%s). "
                "Add an Alembic migration for durable tables or run "
                "`python -m api.db.reset` (make dev does) for ephemeral tables.",
                ", ".join(missing),
            )

    logger.info("Database schema ready")


async def init_db() -> None:
    """Prepare the database at API start.

    Creates missing tables, and clears the ephemeral ones only when
    AEVOM_RESET_EPHEMERAL_ON_START is true (see reset_ephemeral_on_start).
    """
    if reset_ephemeral_on_start():
        from .reset import reset_ephemeral

        await reset_ephemeral()
    else:
        await ensure_schema()


async def close_db() -> None:
    """Close database connections.
    
    Call this on application shutdown.
    """
    engine = get_async_engine()
    await engine.dispose()
    get_async_engine.cache_clear()



