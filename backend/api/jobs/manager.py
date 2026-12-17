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

"""Job manager for async tool execution with database-backed tracking.

This module handles the lifecycle of async tool jobs:
1. Create job record when tool is invoked
2. Execute tool (potentially in background)
3. Update status as execution progresses
4. Store results for retrieval via polling

P0 architecture-contracts update (see internal_docs/docs/0001-architecture-boundaries.md):
tools opted into job tracking (``tool.is_async == True``) can now report
upstream-queued state (an NVCF 202 response) back into the ``Job`` row via a
``JobProgressHandle`` made available on the tool for the duration of
``start_job``'s call to ``tool.execute()``. This does not implement full
poll-and-resume -- it makes the queued case observable and recorded instead
of only surfacing as an error message.
"""

import asyncio
import hashlib
import json
import logging
import os
import uuid
from datetime import datetime
from typing import Any, Optional

import anyio
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.models import Job, JobStatus
from api.db.repository import JobRepository
from api.jobs import telemetry as job_telemetry
from api.jobs.store import JobStore, SqlJobStore
from api.tools.base import (
    BackgroundSubmitError,
    BackgroundTool,
    BaseTool,
    ContentType,
    ToolResult,
    _job_handle_ctx,
)

logger = logging.getLogger(__name__)


MAX_ACTIVE_JOBS_PER_SESSION = int(os.environ.get("AEVOM_MAX_ACTIVE_JOBS_PER_SESSION", "4"))


def idempotency_key(tool_name: str, arguments: dict[str, Any], session_id: Optional[str]) -> str:
    """Same tool, same arguments, same session: the same job."""
    canonical = json.dumps({"tool": tool_name, "args": arguments, "session": session_id},
                           sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


async def cancel_background_job(job: dict[str, Any], store: JobStore, registry) -> dict[str, Any]:
    """Stop a background job: ask its service to cancel, then mark it CANCELLED.

    Returns the job's final row. A job that already finished is left as it is.
    """
    if job["status"] not in (JobStatus.PENDING.value, JobStatus.QUEUED_UPSTREAM.value, JobStatus.RUNNING.value):
        return job
    tool = registry.get(job["tool_name"])
    if isinstance(tool, BackgroundTool) and job.get("upstream_job_id"):
        try:
            await tool.cancel(job["upstream_job_id"])
        except Exception as exc:  # the job is marked cancelled either way; the reset cleans up
            logger.warning("Service did not confirm cancelling job %s: %s", job["id"], exc)
    await store.update(job["id"], status=JobStatus.CANCELLED, error="Cancelled at the user's request.")
    job_telemetry.finished(job, "cancelled", error="Cancelled at the user's request.")
    return await store.get(job["id"]) or job


class JobProgressHandle:
    """Lets a tool report progress into its tracked ``Job`` while it runs.

    Bound to ``api.tools.base._job_handle_ctx`` for the duration of
    ``JobManager.start_job``'s call to ``tool.execute()``, so a tool such as
    ``NvidiaApiTool`` can call ``self._job_handle.record_upstream_pending(...)``
    without importing ``JobManager`` directly (avoids a base/jobs import
    cycle) and without every tool needing to know a ``JobManager`` exists.
    """

    def __init__(self, manager: "JobManager", job_id: uuid.UUID):
        self._manager = manager
        self._job_id = job_id

    async def record_upstream_pending(
        self, upstream_job_id: str, poll_after: Optional[datetime] = None
    ) -> None:
        """Record that the upstream provider queued this job instead of
        returning a result within the poll window."""
        await self._manager.record_upstream_pending(
            self._job_id, upstream_job_id, poll_after=poll_after
        )


class JobManager:
    """Manages async tool job lifecycle.

    The JobManager coordinates between the tool registry and database
    to track async tool executions.

    Example:
        async with get_async_session() as session:
            manager = JobManager(session)

            # Start async job
            job = await manager.start_job(rdkit_tool, {"smiles": "CCO"})

            # Later, check status
            status = await manager.get_job_status(job.id)

            # When complete, get result
            result = await manager.get_job_result(job.id)
    """

    def __init__(self, session: AsyncSession, background_store: Optional[JobStore] = None):
        """Initialize with database session.

        Args:
            session: SQLAlchemy async session.
            background_store: Where background jobs are recorded. Defaults to
                the database, through sessions of its own (see api.jobs.store).
        """
        self._session = session
        self._repo = JobRepository(session)
        self._background_store = background_store

    async def submit_background(
        self,
        tool: BackgroundTool,
        arguments: dict[str, Any],
        session_id: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> tuple[ToolResult, Optional[str], Optional[str]]:
        """Start a background job and return to the model at once.

        The service accepts the job, its row is committed (in a session of its
        own, so the reconciler sees it while this chat request is still
        streaming), and the model gets the job id. JobReconciler takes it from
        there.
        """
        if self._background_store is None:
            self._background_store = SqlJobStore()
        store = self._background_store

        key = idempotency_key(tool.name, arguments, session_id)
        if session_id:
            existing = await store.find_active(session_id, key)
            if existing is not None:
                text = (
                    f"That {tool.job_type} job is already running as job {existing['id']}; "
                    "no second one was started. Its progress shows in the Task strip."
                )
                result = ToolResult.text(text, metadata={"job_id": existing["id"], "job_type": tool.job_type})
                result.job_id = existing["id"]
                return result, existing["id"], existing["status"]
            active = await store.count_active(session_id)
            if active >= MAX_ACTIVE_JOBS_PER_SESSION:
                return ToolResult.error(
                    f"This session already has {active} background job(s) running, the most it may run at "
                    "once. Wait for one to finish (the Task strip shows them) or cancel one with job_cancel."
                ), None, None

        try:
            waits_for = await tool.dependency(arguments, session_id)
            if waits_for:
                return await self._submit_pending(tool, arguments, session_id, request_id, key, waits_for)
            submitted = await tool.submit(arguments)
        except BackgroundSubmitError as exc:
            if exc.invalid_arguments:
                return ToolResult.invalid_arguments(str(exc)), None, None
            return ToolResult.error(str(exc)), None, None

        # Commit any session-scoped artifacts written during tool.submit() (or earlier
        # in the same turn, e.g. manifest_ref or receptor_ref) BEFORE the Job row is
        # inserted in SqlJobStore's separate DB session; otherwise JobReconciler can
        # claim the job within ~1s and fail with ArtifactNotFoundError.
        if self._session is not None and hasattr(self._session, "commit"):
            await self._session.commit()

        create_kwargs: dict[str, Any] = {
            "tool_name": tool.name,
            "arguments": arguments,
            "session_id": session_id,
            "request_id": request_id,
            "job_type": tool.job_type,
            "upstream_job_id": submitted.upstream_id,
            "progress": submitted.progress,
            "idempotency_key": key,
        }
        if submitted.result:
            create_kwargs["result"] = submitted.result
        try:
            job = await store.create(**create_kwargs)
        except TypeError:
            create_kwargs.pop("result", None)
            job = await store.create(**create_kwargs)
            if submitted.result:
                await store.update(job["id"], result=submitted.result)
                job = await store.get(job["id"]) or job
        job_id = job["id"]
        job_telemetry.job_event("job.submit", job)
        text = " ".join(part for part in (
            f"Started {tool.job_type} job {job_id}.",
            submitted.message,
            "It runs in the background and its progress shows in the Task strip, so the "
            f"conversation can go on. Call job_status with job_id='{job_id}' when the user "
            "asks about it or you need its result -- once, not in a loop.",
        ) if part)
        result = ToolResult.text(text, metadata={"job_id": job_id, "job_type": tool.job_type})
        result.job_id = job_id
        return result, job_id, job["status"]

    async def _submit_pending(self, tool: BackgroundTool, arguments: dict[str, Any], session_id, request_id,
                              key: str, waits_for: str) -> tuple[ToolResult, Optional[str], Optional[str]]:
        """Record a job that starts once ``waits_for`` completes; the reconciler submits it then."""
        job = await self._background_store.create(
            tool_name=tool.name,
            arguments=arguments,
            session_id=session_id,
            request_id=request_id,
            job_type=tool.job_type,
            upstream_job_id=None,
            progress={"phase": "waiting", "fraction": 0.0, "waiting_for": waits_for},
            idempotency_key=key,
            depends_on_job_id=waits_for,
        )
        job_id = job["id"]
        job_telemetry.job_event("job.submit", job, **{"job.depends_on": waits_for})
        text = (
            f"Queued {tool.job_type} job {job_id}: it starts by itself when job {waits_for} finishes, and "
            "fails with the reason if that job fails. Its progress shows in the Task strip, so the "
            f"conversation can go on. Call job_status with job_id='{job_id}' when the user asks -- once, "
            "not in a loop."
        )
        result = ToolResult.text(text, metadata={"job_id": job_id, "job_type": tool.job_type})
        result.job_id = job_id
        return result, job_id, job["status"]

    async def start_job(
        self,
        tool: BaseTool,
        arguments: dict[str, Any],
        session_id: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> Job:
        """Start an async tool job.

        Creates a job record and begins execution.
        For truly long-running tools, this would spawn a background task.
        For now, it executes synchronously but tracks via the database.

        Args:
            tool: Tool to execute.
            arguments: Arguments for the tool.
            session_id: Session that started the job, when known.
            request_id: Request that started the job, when known.

        Returns:
            Created Job instance.
        """
        # Create pending job
        job = await self._repo.create(
            tool_name=tool.name,
            arguments=arguments,
            session_id=session_id,
            request_id=request_id,
        )

        # Update to running
        await self._repo.update_status(job.id, JobStatus.RUNNING)

        # Make a progress handle available to the tool for the duration of
        # execute(), so it can report upstream-queued state (or, in future,
        # other progress) back into this job row without a direct dependency
        # on JobManager. Token-based reset mirrors the storage/session_id/
        # request_id ContextVar pattern in api.tools.base.
        handle_token = _job_handle_ctx.set(JobProgressHandle(self, job.id))
        try:
            # Execute the tool
            result = await tool.execute(arguments)

            # Convert result to storable format
            result_data = self._result_to_dict(result)

            # Update to completed with result
            job = await self._repo.update_status(
                job.id,
                JobStatus.COMPLETED,
                result=result_data,
            )

        except asyncio.CancelledError:
            await self._mark_cancelled(job.id)
            raise
        except Exception as e:
            # Update to failed with error
            job = await self._repo.update_status(
                job.id,
                JobStatus.FAILED,
                error=str(e),
            )
        finally:
            _job_handle_ctx.reset(handle_token)

        return job

    async def _mark_cancelled(self, job_id: uuid.UUID) -> None:
        """Record CANCELLED on a job whose awaiting task was cancelled.

        Shields the DB update from an enclosing anyio/asyncio cancel scope
        (e.g. SSE client disconnect) so cancelled inline jobs do not remain
        stuck in RUNNING. Never raises out of cleanup or masks CancelledError.
        """
        try:
            with anyio.move_on_after(5.0, shield=True):
                await self._repo.update_status(
                    job_id,
                    JobStatus.CANCELLED,
                    error="Cancelled before completion.",
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to mark cancelled job %s as CANCELLED: %s", job_id, exc
            )

    async def record_upstream_pending(
        self,
        job_id: uuid.UUID,
        upstream_job_id: str,
        poll_after: Optional[datetime] = None,
    ) -> Optional[Job]:
        """Mark a job as queued upstream (e.g. an NVCF 202 response).

        Does not attempt to resume the job -- see module docstring. This only
        makes the queued case observable in ``jobs.status``/``upstream_job_id``
        instead of only surfacing as an error message to the model.
        """
        return await self._repo.update_status(
            job_id,
            JobStatus.QUEUED_UPSTREAM,
            upstream_job_id=upstream_job_id,
            poll_after=poll_after,
        )

    async def execute_tool_with_tracking(
        self,
        tool: BaseTool,
        arguments: dict[str, Any],
        session_id: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> tuple[ToolResult, Optional[str], Optional[str]]:
        """Execute a tool with optional job tracking.

        If the tool is async (tool.is_async == True), creates a job
        and returns immediately with the job ID.
        Otherwise, executes synchronously.

        Args:
            tool: Tool to execute.
            arguments: Arguments for the tool.
            session_id: Session that started the job, when known.
            request_id: Request that started the job, when known.

        Returns:
            Tuple of (ToolResult, job_id or None, job_status or None). The
            status accompanies the id because an id alone only says a job
            existed -- what an eval or a training reward asserts on is the
            state it reached (ADR 0001).
        """
        if tool.is_async:
            # Create job and execute with tracking
            job = await self.start_job(
                tool, arguments, session_id=session_id, request_id=request_id
            )
            job_id, job_status = str(job.id), job.status.value

            if job.status == JobStatus.COMPLETED:
                # Job completed quickly, return result directly
                result = self._dict_to_result(job.result)
                return result, job_id, job_status
            elif job.status == JobStatus.FAILED:
                return ToolResult.error(job.error or "Job failed"), job_id, job_status
            elif job.status == JobStatus.CANCELLED:
                return ToolResult.error(job.error or "Job cancelled"), job_id, job_status
            elif job.status == JobStatus.QUEUED_UPSTREAM:
                return ToolResult.error(
                    job.error
                    or f"Job {job.id} was queued by the upstream provider "
                    f"(upstream id: {job.upstream_job_id}) and cannot yet be "
                    "resumed. Retry with a smaller or simpler request."
                ), job_id, job_status
            else:
                # Job still running (for future async execution)
                return ToolResult.text(
                    f"Job started with ID: {job.id}. Poll /api/jobs/{job.id} for status."
                ), job_id, job_status
        else:
            # Synchronous execution without job tracking
            result = await tool.execute(arguments)
            return result, None, None

    async def get_job(self, job_id: uuid.UUID) -> Optional[Job]:
        """Get a job by ID.

        Args:
            job_id: UUID of the job.

        Returns:
            Job instance or None.
        """
        return await self._repo.get(job_id)

    async def get_job_status(
        self, job_id: uuid.UUID, *, session_id: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        """Get job status and result if complete.

        Args:
            job_id: UUID of the job.
            session_id: Only return the job if this session started it. A job
                another session owns is reported as missing.

        Returns:
            Dict with status info or None if job not found.
        """
        job = await self._repo.get(job_id)
        if job is None:
            return None
        if session_id is not None and job.session_id != session_id:
            return None

        response = {
            "id": str(job.id),
            "status": job.status.value,
            "tool_name": job.tool_name,
        }

        if job.status == JobStatus.COMPLETED and job.result:
            response["result"] = job.result
        elif job.status == JobStatus.FAILED and job.error:
            response["error"] = job.error
        elif job.status == JobStatus.QUEUED_UPSTREAM:
            response["upstream_job_id"] = job.upstream_job_id

        return response

    async def get_job_result(self, job_id: uuid.UUID) -> Optional[ToolResult]:
        """Get the result of a completed job.

        Args:
            job_id: UUID of the job.

        Returns:
            ToolResult or None if job not found or not complete.
        """
        job = await self._repo.get(job_id)
        if job is None:
            return None

        if job.status == JobStatus.COMPLETED and job.result:
            return self._dict_to_result(job.result)
        elif job.status == JobStatus.FAILED:
            return ToolResult.error(job.error or "Job failed")
        else:
            return None

    def _result_to_dict(self, result: ToolResult) -> dict[str, Any]:
        """Convert ToolResult to dictionary for storage."""
        return {
            "content_type": result.content_type.value,
            "data": result.data,
            "metadata": result.metadata,
        }

    def _dict_to_result(self, data: dict[str, Any]) -> ToolResult:
        """Convert stored dictionary back to ToolResult."""
        return ToolResult(
            content_type=ContentType(data["content_type"]),
            data=data["data"],
            metadata=data.get("metadata", {}),
        )
