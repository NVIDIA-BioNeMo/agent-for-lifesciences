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

"""Periodic TTL cleanup for expired sessions and orphaned blob-store objects.

Sessions survive routine deployments instead of being dropped on every upgrade,
so this sweeper bounds storage growth:

1. Whole-session TTL sweep (Postgres + S3): finds sessions whose latest
   activity across conversations, artifacts, jobs, findings and candidates is
   older than ``AEVOM_SESSION_MAX_AGE_HOURS`` (default: ``AEVOM_BLOB_MAX_AGE_HOURS``,
   72 h), skips sessions with active jobs or a live Redis ownership key,
   deletes all ephemeral rows in FK-safe order, and removes their S3 blobs.
2. Per-artifact ``expires_at`` cleanup via ``DataStorageService.cleanup_expired()``.
3. Orphan S3 blob backstop via ``DataStorageService.sweep_old_blobs()`` so
   objects without a catalogue row are still bounded by ``AEVOM_BLOB_MAX_AGE_HOURS``.

A Redis lock lets only one API replica sweep per interval.
"""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from api.auth.ownership import KEY_PREFIX as OWNER_KEY_PREFIX
from api.db.models import (
    Candidate,
    Conversation,
    ConversationCompaction,
    ConversationSummaryNode,
    DataArtifact,
    Finding,
    Job,
    JobStatus,
    Message,
    Turn,
)

from .blobs import BLOB_MAX_AGE_HOURS, BlobBackend

logger = logging.getLogger(__name__)

SWEEP_INTERVAL_S = 3600
SESSION_SWEEP_LOCK_KEY = "aevom:session-sweep-lock"
_ACTIVE_JOB_STATUSES = (JobStatus.PENDING, JobStatus.RUNNING)


def _env_positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "")
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


SESSION_MAX_AGE_HOURS = _env_positive_int("AEVOM_SESSION_MAX_AGE_HOURS", BLOB_MAX_AGE_HOURS)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


async def sweep_expired_sessions(
    db_session: AsyncSession,
    blobs: Optional[BlobBackend],
    max_age_s: int,
    redis: Any = None,
    *,
    now: Optional[datetime] = None,
) -> int:
    """Delete whole expired sessions (ephemeral Postgres rows and their S3 blobs).

    A session is eligible only when:
    - Its ``session_id`` is non-null (shared/training rows with ``session_id IS NULL``
      are never touched).
    - Its newest timestamp across ``conversations.updated_at``,
      ``data_artifacts.created_at``, ``jobs.updated_at``, ``findings.created_at``
      and ``candidates.updated_at`` is strictly older than ``now - max_age_s``.
    - It has no ``PENDING`` or ``RUNNING`` jobs.
    - When ``redis`` is provided, its ``aevom:session_owner:{sid}`` key no longer
      exists (failing closed if Redis cannot be queried).

    Returns:
        Number of expired sessions removed.
    """
    cutoff = _as_utc(now or datetime.now(timezone.utc)) - timedelta(seconds=max_age_s)

    last_activity: dict[str, datetime] = {}
    sources = (
        (Conversation.session_id, Conversation.updated_at),
        (DataArtifact.session_id, DataArtifact.created_at),
        (Job.session_id, Job.updated_at),
        (Finding.session_id, Finding.created_at),
        (Candidate.session_id, Candidate.updated_at),
    )
    for sid_col, ts_col in sources:
        rows = await db_session.execute(
            select(sid_col, func.max(ts_col))
            .where(sid_col.is_not(None))
            .group_by(sid_col)
        )
        for sid, latest in rows.all():
            if not sid or latest is None:
                continue
            latest_utc = _as_utc(latest)
            prev = last_activity.get(sid)
            if prev is None or latest_utc > prev:
                last_activity[sid] = latest_utc

    if not last_activity:
        return 0

    active_rows = await db_session.execute(
        select(Job.session_id)
        .where(Job.session_id.is_not(None), Job.status.in_(_ACTIVE_JOB_STATUSES))
        .distinct()
    )
    active_job_sessions = {row[0] for row in active_rows.all() if row[0]}

    candidates = [
        sid
        for sid, latest in last_activity.items()
        if latest < cutoff and sid not in active_job_sessions
    ]
    if not candidates:
        return 0

    expired: list[str] = []
    for sid in candidates:
        if redis is not None:
            try:
                if await redis.get(f"{OWNER_KEY_PREFIX}{sid}") is not None:
                    continue
            except Exception as exc:
                logger.warning(
                    "Skipping session %s during TTL sweep because Redis ownership check failed: %s",
                    sid,
                    exc,
                )
                continue
        expired.append(sid)

    if not expired:
        return 0

    swept_sessions = 0
    for sid in expired:
        uri_rows = await db_session.execute(
            select(DataArtifact.storage_uri).where(
                DataArtifact.session_id == sid,
                DataArtifact.storage_uri.is_not(None),
            )
        )
        storage_uris = [row[0] for row in uri_rows.all() if row[0]]

        conv_rows = await db_session.execute(
            select(Conversation.id).where(Conversation.session_id == sid)
        )
        conv_ids = [row[0] for row in conv_rows.all()]

        # Explicit FK-safe child-before-parent deletes so Postgres and SQLite
        # behave identically without depending on PRAGMA foreign_keys.
        if conv_ids:
            turn_rows = await db_session.execute(
                select(Turn.id).where(Turn.conversation_id.in_(conv_ids))
            )
            turn_ids = [row[0] for row in turn_rows.all()]
            if turn_ids:
                await db_session.execute(delete(Message).where(Message.turn_id.in_(turn_ids)))
            await db_session.execute(delete(Turn).where(Turn.conversation_id.in_(conv_ids)))
            await db_session.execute(
                delete(ConversationCompaction).where(
                    ConversationCompaction.conversation_id.in_(conv_ids)
                )
            )
            await db_session.execute(
                delete(ConversationSummaryNode).where(
                    ConversationSummaryNode.conversation_id.in_(conv_ids)
                )
            )

        await db_session.execute(delete(Finding).where(Finding.session_id == sid))
        await db_session.execute(delete(Candidate).where(Candidate.session_id == sid))
        await db_session.execute(delete(Job).where(Job.session_id == sid))
        await db_session.execute(delete(DataArtifact).where(DataArtifact.session_id == sid))
        if conv_ids:
            await db_session.execute(delete(Conversation).where(Conversation.id.in_(conv_ids)))

        await db_session.commit()
        swept_sessions += 1

        if blobs is not None:
            for uri in storage_uris:
                try:
                    await blobs.delete(uri)
                except Exception as exc:
                    logger.warning("Could not delete blob %s for expired session %s: %s", uri, sid, exc)

    if swept_sessions:
        logger.info(
            "Swept %d expired session(s) inactive for more than %d h",
            swept_sessions,
            max_age_s // 3600,
        )
    return swept_sessions


async def sweep_once(blobs: BlobBackend, max_age_s: int) -> int:
    from api.db.config import get_session_factory

    from .service import DataStorageService

    async with get_session_factory()() as db_session:
        swept = await DataStorageService(db_session, blobs=blobs).sweep_old_blobs(max_age_s)
        await db_session.commit()
    return swept


def _redis_or_none() -> Any:
    try:
        from api.redis import get_redis

        return get_redis()
    except (RuntimeError, ImportError):
        return None


async def sweep_sessions_once(
    blobs: Optional[BlobBackend],
    session_max_age_s: int,
    blob_max_age_s: Optional[int] = None,
    *,
    redis: Any = None,
    lock_ttl_s: Optional[int] = None,
    session_factory: Any = None,
) -> Optional[dict[str, int]]:
    """Run one coordinated sweep cycle across sessions, expired artifacts and orphan blobs.

    Returns ``None`` when another replica already holds this interval's Redis lock.
    """
    if redis is None:
        redis = _redis_or_none()
    if redis is not None:
        ttl = max(1, int(lock_ttl_s if lock_ttl_s is not None else SWEEP_INTERVAL_S * 0.9))
        if not await redis.set(SESSION_SWEEP_LOCK_KEY, "1", nx=True, ex=ttl):
            return None

    if session_factory is None:
        from api.db.config import get_session_factory

        session_factory = get_session_factory()

    from .service import DataStorageService

    effective_blob_age = blob_max_age_s if blob_max_age_s is not None else session_max_age_s
    async with session_factory() as db_session:
        sessions_swept = await sweep_expired_sessions(
            db_session, blobs, session_max_age_s, redis=redis
        )
        storage = DataStorageService(db_session, blobs=blobs)
        artifacts_expired = await storage.cleanup_expired()
        await db_session.commit()
        orphan_blobs = 0
        if blobs is not None:
            orphan_blobs = await storage.sweep_old_blobs(effective_blob_age)
            await db_session.commit()

    return {
        "sessions": sessions_swept,
        "expired_artifacts": artifacts_expired,
        "orphan_blobs": orphan_blobs,
    }


class SessionSweeper:
    """Hourly background sweeper for expired Postgres sessions and S3 blobs."""

    def __init__(
        self,
        blobs: Optional[BlobBackend] = None,
        session_max_age_hours: int = SESSION_MAX_AGE_HOURS,
        blob_max_age_hours: int = BLOB_MAX_AGE_HOURS,
        interval_s: float = SWEEP_INTERVAL_S,
    ):
        self._blobs = blobs
        self._session_max_age_s = session_max_age_hours * 3600
        self._blob_max_age_s = blob_max_age_hours * 3600
        self._interval = interval_s
        self._task: Optional[asyncio.Task] = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name="session-sweeper")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                await sweep_sessions_once(
                    self._blobs,
                    self._session_max_age_s,
                    self._blob_max_age_s,
                    lock_ttl_s=int(self._interval * 0.9),
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Session sweep failed: %s", exc)
            await asyncio.sleep(self._interval)


class BlobSweeper:
    def __init__(self, blobs: BlobBackend, max_age_hours: int = BLOB_MAX_AGE_HOURS,
                 interval_s: float = SWEEP_INTERVAL_S):
        self._blobs = blobs
        self._max_age_s = max_age_hours * 3600
        self._interval = interval_s
        self._task: Optional[asyncio.Task] = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name="blob-sweeper")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                await sweep_once(self._blobs, self._max_age_s)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Blob sweep failed: %s", exc)
            await asyncio.sleep(self._interval)


CAPACITY_INTERVAL_S = 900
CAPACITY_LOCK_KEY = "aevom:blob-capacity-report"


async def _catalogue_usage() -> tuple[int, int]:
    from api.db.config import get_session_factory
    from .repository import DataArtifactRepository

    async with get_session_factory()() as db_session:
        return await DataArtifactRepository(db_session).usage()


async def report_capacity_once(redis=None, tracer=None, usage=None) -> Optional[dict]:
    """Emit a ``blob.capacity`` span with the deployment's artifact usage, from one replica.

    Every replica runs the loop; a Redis lock that outlives most of the interval
    lets only the first one in each interval report. Returns what was reported,
    or None when another replica has this interval.
    """
    from . import service

    if redis is None:
        from api.redis import get_redis

        redis = get_redis()
    if not await redis.set(CAPACITY_LOCK_KEY, "1", nx=True, ex=int(CAPACITY_INTERVAL_S * 0.9)):
        return None
    total, sessions = await (usage or _catalogue_usage)()
    cap = service.DEPLOYMENT_QUOTA_BYTES
    report = {"blob.bytes": total, "blob.sessions": sessions, "blob.cap_bytes": cap}
    if cap > 0:
        report["blob.used_fraction"] = round(total / cap, 4)
    if tracer is None:
        from api.telemetry import get_ops_tracer

        tracer = get_ops_tracer()
    with tracer.start_as_current_span("blob.capacity") as span:
        for key, value in report.items():
            span.set_attribute(key, value)
        try:
            from opentelemetry.trace import Status, StatusCode

            span.set_status(Status(StatusCode.OK))
        except Exception:  # noqa: BLE001
            pass
    if report.get("blob.used_fraction", 0) >= 0.8:
        logger.warning("Artifact store at %.0f%% of its cap (%d bytes, %d sessions)",
                       100 * report["blob.used_fraction"], total, sessions)
    return report


class CapacityReporter:
    """Reports artifact-store usage every CAPACITY_INTERVAL_S (see report_capacity_once)."""

    def __init__(self, interval_s: float = CAPACITY_INTERVAL_S):
        self._interval = interval_s
        self._task: Optional[asyncio.Task] = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name="blob-capacity")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                await report_capacity_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Capacity report failed: %s", exc)
            await asyncio.sleep(self._interval)
