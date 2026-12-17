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

"""Whole-session TTL sweeping across ephemeral tables, S3 blobs, and API replicas."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import time

import pytest
import pytest_asyncio
from api.auth.ownership import KEY_PREFIX as OWNER_KEY_PREFIX
from api.db.models import (
    Base,
    Candidate,
    Conversation,
    ConversationCompaction,
    ConversationSummaryNode,
    DataArtifact,
    Finding,
    Job,
    JobStatus,
    Message,
    TrainingQuery,
    Turn,
)
from api.storage.blobs import MemoryBlobs
from api.storage.sweeper import (
    SESSION_SWEEP_LOCK_KEY,
    sweep_expired_sessions,
    sweep_sessions_once,
)
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

pytest.importorskip("aiosqlite", reason="async SQLite driver for the DB-free suite")


@compiles(JSONB, "sqlite")
def _jsonb_as_json(element, compiler, **kw):  # pragma: no cover - trivial
    return "JSON"


@compiles(UUID, "sqlite")
def _uuid_as_char(element, compiler, **kw):  # pragma: no cover - trivial
    return "CHAR(36)"


class FakeRedis:
    def __init__(self, initial: dict[str, str] | None = None):
        self.store: dict[str, str] = dict(initial or {})

    async def set(self, key: str, value: str, ex: int | None = None, nx: bool = False):
        if nx and key in self.store:
            return None
        self.store[key] = value
        return True

    async def get(self, key: str):
        return self.store.get(key)


@pytest_asyncio.fixture
async def factory():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


async def _seed_full_session(
    db,
    session_id: str,
    ts: datetime,
    *,
    blobs: MemoryBlobs | None = None,
    job_status: JobStatus = JobStatus.COMPLETED,
) -> str:
    """Populate all 9 ephemeral tables for a session with a given timestamp."""
    conv = Conversation(
        session_id=session_id,
        model_id="model-a",
        created_at=ts,
        updated_at=ts,
    )
    db.add(conv)
    await db.flush()

    turn = Turn(conversation_id=conv.id, seq=1, created_at=ts)
    db.add(turn)
    await db.flush()

    db.add(Message(turn_id=turn.id, seq=0, role="user", content="hello", created_at=ts))
    db.add(
        ConversationCompaction(
            conversation_id=conv.id,
            through_turn_seq=1,
            content="summary",
            model_id="model-a",
            estimated_tokens=10,
            created_at=ts,
        )
    )
    db.add(
        ConversationSummaryNode(
            id=f"sum_{session_id}",
            conversation_id=conv.id,
            kind="leaf",
            depth=0,
            min_turn_seq=1,
            max_turn_seq=1,
            child_ids=[],
            content="leaf summary",
            token_count=10,
            artifact_refs=[],
            model_id="model-a",
            summary_source="llm",
            created_at=ts,
        )
    )
    db.add(
        Finding(
            session_id=session_id,
            conversation_id=conv.id,
            tool_name="vina_dock",
            summary="score -9.0",
            created_at=ts,
        )
    )
    db.add(
        Candidate(
            session_id=session_id,
            smiles="CCO",
            origin="vina_dock",
            created_at=ts,
            updated_at=ts,
        )
    )
    db.add(
        Job(
            tool_name="md_equilibrate",
            status=job_status,
            session_id=session_id,
            created_at=ts,
            updated_at=ts,
        )
    )

    uri = f"sessions/{session_id}/ccp4_{session_id}"
    if blobs is not None:
        await blobs.put(uri, b"ccp4-map-bytes")
    db.add(
        DataArtifact(
            id=f"ccp4_{session_id}",
            data_type="ccp4",
            content=None if blobs is not None else b"ccp4-map-bytes",
            storage_uri=uri if blobs is not None else None,
            size_bytes=14,
            session_id=session_id,
            metadata_json={"session_id": session_id},
            created_at=ts,
        )
    )
    await db.commit()
    return uri


async def _row_count(db, model) -> int:
    return int((await db.execute(select(func.count()).select_from(model))).scalar_one())


@pytest.mark.asyncio
async def test_sweeps_expired_session_across_all_ephemeral_tables_and_blobs(factory):
    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    old = now - timedelta(hours=80)
    blobs = MemoryBlobs()

    async with factory() as db:
        uri = await _seed_full_session(db, "expired-s1", old, blobs=blobs)
        # Durable row and shared (session_id IS NULL) artifact must never be touched.
        db.add(TrainingQuery(id="q_keep", query_text="Dock aspirin"))
        await blobs.put("shared/pdb_shared", b"ATOM")
        db.add(
            DataArtifact(
                id="pdb_shared",
                data_type="pdb",
                storage_uri="shared/pdb_shared",
                size_bytes=4,
                session_id=None,
                created_at=old,
            )
        )
        await db.commit()

        swept = await sweep_expired_sessions(db, blobs, max_age_s=72 * 3600, redis=FakeRedis(), now=now)

        assert swept == 1
        assert uri not in blobs.objects
        assert "shared/pdb_shared" in blobs.objects
        for model in (
            Conversation,
            Turn,
            Message,
            ConversationCompaction,
            ConversationSummaryNode,
            Finding,
            Candidate,
            Job,
        ):
            assert await _row_count(db, model) == 0, model.__tablename__
        assert await _row_count(db, DataArtifact) == 1
        assert await _row_count(db, TrainingQuery) == 1


@pytest.mark.asyncio
async def test_preserves_recent_owned_and_active_job_sessions(factory):
    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    old = now - timedelta(hours=90)
    fresh = now - timedelta(hours=10)
    blobs = MemoryBlobs()
    redis = FakeRedis({f"{OWNER_KEY_PREFIX}owned-old": "token-abc"})

    async with factory() as db:
        uri_expired = await _seed_full_session(db, "truly-expired", old, blobs=blobs)
        uri_owned = await _seed_full_session(db, "owned-old", old, blobs=blobs)
        uri_running = await _seed_full_session(
            db, "running-old", old, blobs=blobs, job_status=JobStatus.RUNNING
        )
        uri_pending = await _seed_full_session(
            db, "pending-old", old, blobs=blobs, job_status=JobStatus.PENDING
        )
        # Old conversation, but a fresh candidate keeps the whole session alive.
        uri_fresh_child = await _seed_full_session(db, "mixed-age", old, blobs=blobs)
        db.add(
            Candidate(
                session_id="mixed-age",
                smiles="CCN",
                origin="manual",
                created_at=fresh,
                updated_at=fresh,
            )
        )
        await db.commit()

        swept = await sweep_expired_sessions(db, blobs, max_age_s=72 * 3600, redis=redis, now=now)

        assert swept == 1
        assert uri_expired not in blobs.objects
        for kept in (uri_owned, uri_running, uri_pending, uri_fresh_child):
            assert kept in blobs.objects

        remaining_sessions = set(
            (await db.execute(select(Conversation.session_id))).scalars().all()
        )
        assert remaining_sessions == {"owned-old", "running-old", "pending-old", "mixed-age"}


@pytest.mark.asyncio
async def test_redis_ownership_error_fails_closed(factory):
    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    old = now - timedelta(hours=100)

    class BrokenRedis:
        async def get(self, key: str):
            raise ConnectionError("redis unreachable")

    async with factory() as db:
        await _seed_full_session(db, "s-err", old, blobs=None)
        swept = await sweep_expired_sessions(
            db, None, max_age_s=72 * 3600, redis=BrokenRedis(), now=now
        )
        assert swept == 0
        assert await _row_count(db, Conversation) == 1


@pytest.mark.asyncio
async def test_sweep_sessions_once_uses_redis_lock_and_sweeps_orphans(factory):
    old = datetime.now(timezone.utc) - timedelta(hours=100)
    blobs = MemoryBlobs()
    redis = FakeRedis()

    async with factory() as db:
        await _seed_full_session(db, "expired-s", old, blobs=blobs)
        # An artifact with an explicit past expires_at inside a fresh session
        db.add(
            DataArtifact(
                id="pdb_expiring",
                data_type="pdb",
                content=b"ATOM",
                size_bytes=4,
                session_id="fresh-s",
                created_at=datetime.now(timezone.utc),
                expires_at=old,
            )
        )
        await db.commit()

    # Orphan blob with no DB row, older than blob max age
    await blobs.put("sessions/ghost/ccp4_orphan", b"orphan")
    blobs.objects["sessions/ghost/ccp4_orphan"] = (b"orphan", time.time() - 100 * 3600)

    first = await sweep_sessions_once(
        blobs,
        session_max_age_s=72 * 3600,
        blob_max_age_s=72 * 3600,
        redis=redis,
        session_factory=factory,
    )
    assert first == {"sessions": 1, "expired_artifacts": 1, "orphan_blobs": 1}
    assert SESSION_SWEEP_LOCK_KEY in redis.store
    assert "sessions/ghost/ccp4_orphan" not in blobs.objects

    # Second replica in the same interval sees the lock and skips.
    second = await sweep_sessions_once(
        blobs,
        session_max_age_s=72 * 3600,
        blob_max_age_s=72 * 3600,
        redis=redis,
        session_factory=factory,
    )
    assert second is None
