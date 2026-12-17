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

"""Where background jobs are recorded, outside any one request's transaction.

A background job's row has to be visible to the reconciler as soon as the
tool returns, while the chat request that submitted it is still streaming and
its own database session uncommitted. So every operation here opens a session
of its own and commits before returning. Rows travel as ``Job.to_dict()``
dicts, which keeps callers (and tests, via ``InMemoryJobStore``) free of ORM
objects bound to a closed session.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Protocol

from api.db.models import JobStatus
from api.db.repository import JobRepository

# PENDING: a background job waiting for the one it depends on (depends_on_job_id).
ACTIVE_STATUSES = (JobStatus.PENDING, JobStatus.QUEUED_UPSTREAM, JobStatus.RUNNING)
TERMINAL_STATUSES = (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED)


class JobStore(Protocol):
    async def create(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        session_id: Optional[str],
        request_id: Optional[str],
        job_type: str,
        upstream_job_id: str,
        progress: dict[str, Any],
        idempotency_key: Optional[str] = None,
        depends_on_job_id: Optional[str] = None,
        result: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]: ...

    async def get(self, job_id: str) -> Optional[dict[str, Any]]: ...

    async def list_active(self) -> list[dict[str, Any]]: ...

    async def list_for_session(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]: ...

    async def update(self, job_id: str, **fields: Any) -> None: ...

    async def claim(self, job_id: str, owner: str, lease_s: float) -> bool:
        """Take or extend the reconciler lease; False if another owner holds a live one."""
        ...

    async def release(self, owner: str) -> None:
        """Drop every lease ``owner`` holds."""
        ...

    async def find_active(self, session_id: str, idempotency_key: str) -> Optional[dict[str, Any]]: ...

    async def count_active(self, session_id: str) -> int: ...

    async def list_unnotified(self, session_id: str) -> list[dict[str, Any]]:
        """Finished background jobs the agent has not been told about yet."""
        ...


def _uuid(job_id: str) -> Optional[uuid.UUID]:
    try:
        return uuid.UUID(job_id)
    except (ValueError, TypeError):
        return None


class SqlJobStore:
    def __init__(self, session_factory=None):
        if session_factory is None:
            from api.db.config import get_session_factory

            session_factory = get_session_factory()
        self._session_factory = session_factory

    async def create(self, *, tool_name, arguments, session_id, request_id, job_type, upstream_job_id,
                     progress, idempotency_key=None, depends_on_job_id=None, result=None) -> dict[str, Any]:
        async with self._session_factory() as session:
            job = await JobRepository(session).create(
                tool_name=tool_name,
                arguments=arguments,
                session_id=session_id,
                request_id=request_id,
                status=JobStatus.PENDING if depends_on_job_id else JobStatus.QUEUED_UPSTREAM,
                job_type=job_type,
                upstream_job_id=upstream_job_id,
                progress=progress,
                idempotency_key=idempotency_key,
                depends_on_job_id=_uuid(depends_on_job_id) if depends_on_job_id else None,
                result=result,
            )
            row = job.to_dict()
            await session.commit()
            return row

    async def get(self, job_id: str) -> Optional[dict[str, Any]]:
        key = _uuid(job_id)
        if key is None:
            return None
        async with self._session_factory() as session:
            job = await JobRepository(session).get(key)
            return job.to_dict() if job else None

    async def list_active(self) -> list[dict[str, Any]]:
        async with self._session_factory() as session:
            return [job.to_dict() for job in await JobRepository(session).list_active_background()]

    async def list_for_session(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]:
        async with self._session_factory() as session:
            return [job.to_dict() for job in await JobRepository(session).list_for_session(session_id, limit)]

    async def update(self, job_id: str, **fields: Any) -> None:
        key = _uuid(job_id)
        if key is None:
            return
        fields.setdefault("updated_at", datetime.now(timezone.utc))
        async with self._session_factory() as session:
            await JobRepository(session).update_fields(key, **fields)
            await session.commit()

    async def claim(self, job_id: str, owner: str, lease_s: float) -> bool:
        key = _uuid(job_id)
        if key is None:
            return False
        async with self._session_factory() as session:
            claimed = await JobRepository(session).claim(key, owner, lease_s)
            await session.commit()
            return claimed

    async def release(self, owner: str) -> None:
        async with self._session_factory() as session:
            await JobRepository(session).release_claims(owner)
            await session.commit()

    async def find_active(self, session_id: str, idempotency_key: str) -> Optional[dict[str, Any]]:
        async with self._session_factory() as session:
            job = await JobRepository(session).find_active_by_key(session_id, idempotency_key)
            return job.to_dict() if job else None

    async def count_active(self, session_id: str) -> int:
        async with self._session_factory() as session:
            return await JobRepository(session).count_active_background(session_id)

    async def list_unnotified(self, session_id: str) -> list[dict[str, Any]]:
        async with self._session_factory() as session:
            return [job.to_dict() for job in await JobRepository(session).list_unnotified(session_id)]


class InMemoryJobStore:
    """The same contract without a database, for tests and harnesses."""

    def __init__(self):
        self.jobs: dict[str, dict[str, Any]] = {}

    async def create(self, *, tool_name, arguments, session_id, request_id, job_type, upstream_job_id,
                     progress, idempotency_key=None, depends_on_job_id=None, result=None) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        row = {
            "id": str(uuid.uuid4()),
            "tool_name": tool_name,
            "status": (JobStatus.PENDING if depends_on_job_id else JobStatus.QUEUED_UPSTREAM).value,
            "arguments": arguments,
            "result": result,
            "error": None,
            "created_at": now,
            "updated_at": now,
            "session_id": session_id,
            "request_id": request_id,
            "upstream_job_id": upstream_job_id,
            "poll_after": None,
            "job_type": job_type,
            "progress": progress,
            "claimed_by": None,
            "claimed_until": None,
            "idempotency_key": idempotency_key,
            "notified_at": None,
            "depends_on_job_id": depends_on_job_id,
        }
        self.jobs[row["id"]] = row
        return dict(row)

    async def get(self, job_id: str) -> Optional[dict[str, Any]]:
        row = self.jobs.get(job_id)
        return dict(row) if row else None

    def _active(self, row) -> bool:
        return bool(row["job_type"]) and row["status"] in {s.value for s in ACTIVE_STATUSES}

    async def list_active(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.jobs.values() if self._active(r)]

    async def list_for_session(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]:
        rows = [dict(r) for r in self.jobs.values() if r["session_id"] == session_id]
        return sorted(rows, key=lambda r: r["created_at"], reverse=True)[:limit]

    async def update(self, job_id: str, **fields: Any) -> None:
        row = self.jobs.get(job_id)
        if row is None:
            return
        for key, value in fields.items():
            row[key] = value.value if isinstance(value, JobStatus) else value
        row["updated_at"] = datetime.now(timezone.utc).isoformat()

    async def claim(self, job_id: str, owner: str, lease_s: float) -> bool:
        row = self.jobs.get(job_id)
        if row is None:
            return False
        now = datetime.now(timezone.utc)
        until = row["claimed_until"]
        if row["claimed_by"] not in (None, owner) and until is not None and until > now:
            return False
        row["claimed_by"] = owner
        row["claimed_until"] = now + timedelta(seconds=lease_s)
        return True

    async def release(self, owner: str) -> None:
        for row in self.jobs.values():
            if row["claimed_by"] == owner:
                row["claimed_by"] = row["claimed_until"] = None

    async def find_active(self, session_id: str, idempotency_key: str) -> Optional[dict[str, Any]]:
        for row in self.jobs.values():
            if row["session_id"] == session_id and row["idempotency_key"] == idempotency_key and self._active(row):
                return dict(row)
        return None

    async def count_active(self, session_id: str) -> int:
        return sum(1 for r in self.jobs.values() if r["session_id"] == session_id and self._active(r))

    async def list_unnotified(self, session_id: str) -> list[dict[str, Any]]:
        terminal = {s.value for s in TERMINAL_STATUSES}
        return [dict(r) for r in self.jobs.values()
                if r["session_id"] == session_id and r["job_type"] and r["status"] in terminal
                and r["notified_at"] is None]
