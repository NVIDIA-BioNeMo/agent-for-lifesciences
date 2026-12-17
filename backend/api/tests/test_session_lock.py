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

"""Concurrent tool calls must be able to share one request's AsyncSession.

LangGraph runs the tool calls of one step concurrently, against the request's
single session. Nine dock_library calls in one step once failed eight times
over with "Session is already flushing"; these tests are that step.
"""

import asyncio
import time

import pytest
import pytest_asyncio
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from api.db.models import Base
from api.db.session_lock import session_lock
from api.jobs.manager import JobManager
from api.storage import blobs as blob_module
from api.storage import scoped_storage
from api.tools.base import ContentType, ToolResult

pytest.importorskip("aiosqlite", reason="async SQLite driver for the DB-free suite")

PARALLEL = 9


@compiles(JSONB, "sqlite")
def _jsonb_as_json(element, compiler, **kw):  # pragma: no cover - trivial
    return "JSON"


@compiles(UUID, "sqlite")
def _uuid_as_char(element, compiler, **kw):  # pragma: no cover - trivial
    return "CHAR(36)"


@pytest_asyncio.fixture
async def session(monkeypatch):
    monkeypatch.setattr(blob_module, "_backend", None)
    monkeypatch.setattr(blob_module, "_configured", True)
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    db = async_sessionmaker(engine, expire_on_commit=False)()
    yield db
    await db.close()
    await engine.dispose()


class SlowDock:
    """A job-tracked tool, as dock_library is: is_async, with real work to wait on."""

    name = "dock_library"
    is_async = True

    def __init__(self, seconds: float = 0.01):
        self.seconds = seconds

    async def execute(self, arguments):
        await asyncio.sleep(self.seconds)
        return ToolResult.text(f"docked batch {arguments['batch']}")


@pytest.mark.asyncio
async def test_parallel_job_tracked_calls_on_one_session_all_succeed(session):
    manager = JobManager(session)

    results = await asyncio.gather(
        *[
            manager.execute_tool_with_tracking(SlowDock(), {"batch": i}, session_id="s")
            for i in range(PARALLEL)
        ],
        return_exceptions=True,
    )

    failures = [r for r in results if isinstance(r, Exception)]
    assert not failures, failures
    assert all(r[0].content_type is not ContentType.ERROR for r in results), [r[0].data for r in results]
    assert {r[2] for r in results} == {"completed"}


@pytest.mark.asyncio
async def test_the_tool_work_itself_still_runs_in_parallel(session):
    """Only the milliseconds of database work queue; the docking does not."""
    manager = JobManager(session)
    started = time.monotonic()

    await asyncio.gather(
        *[
            manager.execute_tool_with_tracking(SlowDock(0.2), {"batch": i}, session_id="s")
            for i in range(PARALLEL)
        ]
    )

    assert time.monotonic() - started < 0.2 * PARALLEL / 2


@pytest.mark.asyncio
async def test_parallel_artifact_writes_on_one_session_all_land(session):
    storage = scoped_storage(session, "s")

    refs = await asyncio.gather(
        *[storage.store("smiles", f"C{'C' * i}O".encode(), description=f"batch {i}") for i in range(20)]
    )
    await storage.commit()

    assert len(set(refs)) == 20
    contents = await asyncio.gather(*[storage.retrieve(ref) for ref in refs])
    assert sorted(contents) == sorted(f"C{'C' * i}O".encode() for i in range(20))


@pytest.mark.asyncio
async def test_the_holding_task_can_take_the_lock_again(session):
    """Repository methods call one another; that must not deadlock."""
    lock = session_lock(session)

    async def nested():
        async with lock:
            async with lock:
                return "ok"

    assert await asyncio.wait_for(nested(), timeout=1.0) == "ok"


@pytest.mark.asyncio
async def test_another_task_waits_for_the_holder(session):
    lock = session_lock(session)
    order = []

    async def holder():
        async with lock:
            order.append("holder in")
            await asyncio.sleep(0.05)
            order.append("holder out")

    async def waiter():
        await asyncio.sleep(0.01)
        async with lock:
            order.append("waiter in")

    await asyncio.gather(holder(), waiter())
    assert order == ["holder in", "holder out", "waiter in"]


@pytest.mark.asyncio
async def test_cancelled_start_job_marks_job_cancelled_not_running(session):
    """Cancelling an inline tracked tool (e.g. SSE disconnect) marks the job CANCELLED."""
    from api.db.models import JobStatus
    from api.db.repository import JobRepository

    started = asyncio.Event()

    class HangingDock:
        name = "dock_library"
        is_async = True

        async def execute(self, arguments):
            started.set()
            await asyncio.sleep(60)
            return ToolResult.text("never")

    manager = JobManager(session)
    task = asyncio.create_task(
        manager.execute_tool_with_tracking(HangingDock(), {"batch": 0}, session_id="s-cancel")
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    jobs = await JobRepository(session).list_for_session("s-cancel")
    assert len(jobs) == 1
    assert jobs[0].status == JobStatus.CANCELLED
    assert jobs[0].error == "Cancelled before completion."


@pytest.mark.asyncio
async def test_parallel_anyio_cancel_scope_marks_all_jobs_cancelled(session):
    """Reproduces 7 parallel dock_library calls cancelled by sse_starlette's anyio scope."""
    import anyio
    from api.db.models import JobStatus
    from api.db.repository import JobRepository

    n_parallel = 7
    started_count = 0
    all_started = asyncio.Event()

    class HangingDock:
        name = "dock_library"
        is_async = True

        async def execute(self, arguments):
            nonlocal started_count
            started_count += 1
            if started_count >= n_parallel:
                all_started.set()
            await asyncio.sleep(60)
            return ToolResult.text("never")

    manager = JobManager(session)

    with anyio.CancelScope() as scope:
        async with anyio.create_task_group() as tg:
            for i in range(n_parallel):
                tg.start_soon(
                    manager.execute_tool_with_tracking,
                    HangingDock(),
                    {"batch": i},
                    "s-anyio",
                )
            await all_started.wait()
            scope.cancel()

    await session.commit()
    jobs = await JobRepository(session).list_for_session("s-anyio")
    assert len(jobs) == n_parallel
    assert all(j.status == JobStatus.CANCELLED for j in jobs), [
        j.status for j in jobs
    ]

