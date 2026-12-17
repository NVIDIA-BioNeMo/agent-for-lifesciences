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

"""Drives background jobs to completion: poll, record progress, collect once.

Started from the app lifespan. Every ``interval`` seconds it asks each
unfinished background job's tool how the job is doing, writes status and
progress to the job row (which the Task strip reads), and when a job completes
calls the tool's ``collect`` inside the job's own session-scoped storage, so
the outputs become artifacts of the session that asked for them.
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable, Optional

from api.db.models import JobStatus
from api.jobs import telemetry as job_telemetry
from api.jobs.store import JobStore, SqlJobStore
from api.tools.base import BackgroundTool, JobPoll, JobStep

logger = logging.getLogger(__name__)

DEFAULT_INTERVAL_S = 2.0
# Consecutive failed polls (service unreachable, errors) before a job is given
# up on: about a minute at the default interval.
MAX_POLL_FAILURES = 30
# Lease on a job while one reconciler polls it, steps it, and collects it.
# A replica that dies loses its jobs to another once its lease runs out.
POLL_LEASE_S = 30.0
STEP_LEASE_S = 300.0
COLLECT_LEASE_S = 900.0
MAX_CONCURRENT_STEP_JOBS = int(os.environ.get("AEVOM_JOB_MAX_STEP_JOBS", "8"))
# A resumable job (its tool can restart it from stored state) rides out a
# longer outage before it is resumed elsewhere or given up on, and is resumed
# at most this many times.
RESUMABLE_OUTAGE_S = float(os.environ.get("AEVOM_JOB_RESUMABLE_OUTAGE_S", "600"))
MAX_RESUMES = int(os.environ.get("AEVOM_JOB_MAX_RESUMES", "3"))


@asynccontextmanager
async def database_storage(session_id: str) -> AsyncIterator[Any]:
    from api.db.config import get_session_factory
    from api.storage import scoped_storage

    async with get_session_factory()() as db_session:
        yield scoped_storage(db_session, session_id)
        await db_session.commit()


class JobReconciler:
    def __init__(
        self,
        registry,
        store: Optional[JobStore] = None,
        storage_scope: Callable[[str], Any] = database_storage,
        interval: float = DEFAULT_INTERVAL_S,
        max_step_jobs: int = MAX_CONCURRENT_STEP_JOBS,
    ):
        self._registry = registry
        self._store = store or SqlJobStore()
        self._storage_scope = storage_scope
        self._interval = interval
        self._max_step_jobs = max(1, int(max_step_jobs))
        self._failures: dict[str, int] = {}
        # When each job's service stopped answering (for the resumable outage window).
        self._unreachable_since: dict[str, float] = {}
        self.clock: Callable[[], float] = time.monotonic
        self._task: Optional[asyncio.Task] = None
        # Step-based jobs run in their own tasks so a slow chunk (e.g. a Vina
        # library batch) never blocks the 2 s polling loop for MD jobs.
        self._step_tasks: dict[str, asyncio.Task] = {}
        self._step_lease_s: float = STEP_LEASE_S
        self._lease_renew_interval_s: float = STEP_LEASE_S / 3.0
        self.owner = f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name="job-reconciler")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        if self._step_tasks:
            tasks = list(self._step_tasks.values())
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._step_tasks.clear()
        # Hand this process's jobs over at once (a reload, a rolling deploy)
        # rather than after their leases run out.
        try:
            await self._store.release(self.owner)
        except Exception as exc:
            logger.warning("Could not release job leases: %s", exc)

    async def wait_for_steps(self) -> None:
        """Await any in-flight step tasks spawned by ``tick()``."""
        tasks = [t for t in self._step_tasks.values() if not t.done()]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _loop(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # keep reconciling whatever one tick hit
                logger.warning("Job reconciler tick failed: %s", exc)
            await asyncio.sleep(self._interval)

    async def tick(self) -> None:
        from api.telemetry import ops_trace_scope

        with ops_trace_scope():
            # Prune finished step tasks so concurrency accounting stays exact.
            for jid in [k for k, task in self._step_tasks.items() if task.done()]:
                self._step_tasks.pop(jid, None)

            for job in await self._store.list_active():
                tool = self._registry.get(job["tool_name"])
                if (
                    isinstance(tool, BackgroundTool)
                    and tool.step_based
                    and job["status"] != JobStatus.PENDING.value
                ):
                    jid = job["id"]
                    if jid in self._step_tasks:
                        continue
                    if len(self._step_tasks) >= self._max_step_jobs:
                        continue
                    if await self._store.claim(jid, self.owner, STEP_LEASE_S):
                        task = asyncio.create_task(
                            self._run_step_job(job, tool),
                            name=f"job-step-{jid[:8]}",
                        )
                        self._step_tasks[jid] = task
                        task.add_done_callback(
                            lambda _t, _jid=jid: self._step_tasks.pop(_jid, None)
                        )
                    continue

                # Several API replicas each run a reconciler; the lease makes sure
                # one of them handles a given job at a time.
                if await self._store.claim(job["id"], self.owner, POLL_LEASE_S):
                    await self._reconcile(job)

    async def _fail(self, job: dict[str, Any], error: str, progress: Optional[dict] = None) -> None:
        self._failures.pop(job["id"], None)
        self._unreachable_since.pop(job["id"], None)
        fields: dict[str, Any] = {"status": JobStatus.FAILED, "error": error}
        if progress is not None:
            fields["progress"] = progress
        await self._store.update(job["id"], **fields)
        job_telemetry.finished(job, "failed", progress, error)

    @asynccontextmanager
    async def _tool_context(self, session_id: str) -> AsyncIterator[Any]:
        """The job's session storage, also set where a tool's ``submit`` looks for it."""
        from api.tools.base import _session_id_ctx, _storage_ctx

        async with self._storage_scope(session_id) as storage:
            storage_token, session_token = _storage_ctx.set(storage), _session_id_ctx.set(session_id)
            try:
                yield storage
            finally:
                _storage_ctx.reset(storage_token)
                _session_id_ctx.reset(session_token)

    async def _start_pending(self, job: dict[str, Any], tool: BackgroundTool) -> None:
        """A job waiting for another: submit it once that one completes, fail it if that one did not."""
        dependency = await self._store.get(job["depends_on_job_id"]) if job.get("depends_on_job_id") else None
        status = (dependency or {}).get("status")
        if status in (JobStatus.QUEUED_UPSTREAM.value, JobStatus.RUNNING.value, JobStatus.PENDING.value):
            return
        if status != JobStatus.COMPLETED.value:
            reason = (dependency or {}).get("error") or ("it no longer exists" if dependency is None else status)
            await self._fail(job, f"The job it was waiting for ({job.get('depends_on_job_id')}) did not "
                                  f"complete: {reason}")
            return
        if not await self._store.claim(job["id"], self.owner, COLLECT_LEASE_S):
            return
        try:
            async with self._tool_context(job["session_id"]):
                submitted = await tool.submit(job.get("arguments") or {})
        except Exception as exc:
            await self._fail(job, f"Could not start after {job.get('depends_on_job_id')} finished: {exc}")
            return
        update_fields: dict[str, Any] = {
            "status": JobStatus.QUEUED_UPSTREAM,
            "upstream_job_id": submitted.upstream_id,
            "progress": submitted.progress,
        }
        if submitted.result:
            update_fields["result"] = submitted.result
        await self._store.update(job["id"], **update_fields)
        job_telemetry.job_event("job.upstream_submit", {**job, "upstream_job_id": submitted.upstream_id})
        await self._store.claim(job["id"], self.owner, POLL_LEASE_S)

    async def _run_step_job(self, job: dict[str, Any], tool: BackgroundTool) -> None:
        """Drive a step-based BackgroundTool across chunks without blocking ``tick()``.

        Persists ``progress`` and ``checkpoint`` after every step so a pod
        restart resumes from completed chunks on another replica, and re-checks
        ``JobStatus.CANCELLED`` before and after every step so cancellation is
        never clobbered.
        """
        job_id = job["id"]
        current: dict[str, Any] = job
        try:
            while True:
                fresh = await self._store.get(job_id)
                if fresh is None:
                    return
                current = fresh
                if current["status"] in (
                    JobStatus.CANCELLED.value,
                    JobStatus.COMPLETED.value,
                    JobStatus.FAILED.value,
                ):
                    return
                if not await self._store.claim(job_id, self.owner, self._step_lease_s):
                    return
                if current["status"] != JobStatus.RUNNING.value:
                    await self._store.update(job_id, status=JobStatus.RUNNING)
                    job_telemetry.queued(current)
                    current = {**current, "status": JobStatus.RUNNING.value}

                async def _renew_step_lease() -> None:
                    interval = max(0.05, float(self._lease_renew_interval_s))
                    while True:
                        await asyncio.sleep(interval)
                        try:
                            renewed = await self._store.claim(
                                job_id, self.owner, self._step_lease_s
                            )
                            if not renewed:
                                logger.warning(
                                    "Step lease renewal rejected for job %s (owner=%s)",
                                    job_id,
                                    self.owner,
                                )
                                return
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            logger.warning(
                                "Step lease renewal error for job %s: %s", job_id, exc
                            )

                heartbeat = asyncio.create_task(
                    _renew_step_lease(), name=f"job-lease-{job_id[:8]}"
                )
                try:
                    async with self._tool_context(current["session_id"]) as storage:
                        outcome = await tool.step(current, storage)
                finally:
                    heartbeat.cancel()
                    await asyncio.gather(heartbeat, return_exceptions=True)

                latest = await self._store.get(job_id)
                if latest is None or latest["status"] == JobStatus.CANCELLED.value:
                    return

                progress = {
                    **(latest.get("progress") or {}),
                    **(outcome.progress or {}),
                }
                if outcome.warnings:
                    existing_warnings = list(progress.get("warnings") or [])
                    seen = {
                        (w.get("code"), w.get("message"))
                        for w in existing_warnings
                        if isinstance(w, dict)
                    }
                    for w in outcome.warnings:
                        key = (w.get("code"), w.get("message")) if isinstance(w, dict) else (None, str(w))
                        if key not in seen:
                            existing_warnings.append(w)
                            seen.add(key)
                    progress["warnings"] = existing_warnings

                merged_result = {
                    **(latest.get("result") or {}),
                    **(outcome.checkpoint or {}),
                }

                if outcome.error:
                    if merged_result:
                        await self._store.update(job_id, result=merged_result)
                    await self._fail(latest, outcome.error, progress=progress)
                    return

                await self._store.update(
                    job_id,
                    status=JobStatus.RUNNING,
                    progress=progress,
                    result=merged_result,
                )

                if outcome.done:
                    latest = await self._store.get(job_id)
                    if latest is None or latest["status"] == JobStatus.CANCELLED.value:
                        return
                    poll = JobPoll(
                        status="completed",
                        progress=progress,
                        warnings=list(progress.get("warnings") or []),
                    )
                    await self._collect(latest, tool, poll, progress)
                    return

                # Yield so concurrent poll ticks and other step jobs interleave cleanly.
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Step job %s failed: %s", job_id, exc, exc_info=True)
            latest = await self._store.get(job_id)
            if latest is not None and latest["status"] != JobStatus.CANCELLED.value:
                await self._fail(
                    latest,
                    f"Background step failed: {exc}",
                    progress=latest.get("progress"),
                )

    async def _resume(self, job: dict[str, Any], tool: BackgroundTool, why: str, retry_on_error: bool = False) -> None:
        """Restart a job its service lost, from the state its tool stored; fail it past MAX_RESUMES.

        ``retry_on_error`` (during an outage) leaves the job for the next tick
        when resubmitting fails, rather than failing it.
        """
        result = dict(job.get("result") or {})
        resume = dict(result.get("resume") or {})
        attempts = int(resume.get("attempts") or 0)
        if attempts >= MAX_RESUMES:
            await self._fail(job, f"{why} It was resumed {attempts} times already, so it is not tried again.",
                             progress=job.get("progress"))
            return
        if not await self._store.claim(job["id"], self.owner, COLLECT_LEASE_S):
            return
        try:
            # The old run may still exist (the service came back with it): stop it, so the
            # same work does not run twice.
            await tool.cancel(job["upstream_job_id"])
        except Exception:
            pass
        try:
            async with self._tool_context(job["session_id"]) as storage:
                submitted = await tool.resume(job, storage)
        except Exception as exc:
            if retry_on_error:
                logger.info("Resuming job %s failed, will retry: %s", job["id"], exc)
                return
            await self._fail(job, f"{why} Resuming it failed: {exc}", progress=job.get("progress"))
            return
        if submitted is None:
            await self._fail(job, f"{why} It cannot be resumed.", progress=job.get("progress"))
            return
        self._failures.pop(job["id"], None)
        self._unreachable_since.pop(job["id"], None)
        resume["attempts"] = attempts + 1
        # The old run may come back (its service restarted and recovered it): stop it once it answers.
        if job.get("upstream_job_id"):
            resume["superseded"] = [*(resume.get("superseded") or []), job["upstream_job_id"]]
        # Kept with the job, not the service's progress, which the next poll replaces.
        resume["warnings"] = [*(resume.get("warnings") or []),
                              {"code": "resumed", "message": f"{why} Resumed: {submitted.message}"}]
        result["resume"] = resume
        progress = {**(submitted.progress or {}), "warnings": list(resume["warnings"])}
        await self._store.update(job["id"], status=JobStatus.QUEUED_UPSTREAM, upstream_job_id=submitted.upstream_id,
                                 progress=progress, result=result)
        job_telemetry.job_event("job.resumed", {**job, "upstream_job_id": submitted.upstream_id},
                                **{"job.resume_reason": why, "job.resume_attempt": resume["attempts"],
                                   "job.resumed_from": job.get("upstream_job_id") or ""})
        await self._store.claim(job["id"], self.owner, POLL_LEASE_S)

    async def _stop_superseded(self, job: dict[str, Any], tool: BackgroundTool) -> None:
        """Cancel runs a resume replaced, once their service answers, so the work does not run twice."""
        result = job.get("result") or {}
        resume = result.get("resume") or {}
        superseded = list(resume.get("superseded") or [])
        if not superseded:
            return
        left = []
        for upstream_id in superseded:
            try:
                await tool.cancel(upstream_id)  # an unknown id is fine: nothing to stop
            except Exception:
                left.append(upstream_id)
        if left != superseded:
            await self._store.update(job["id"], result={**result, "resume": {**resume, "superseded": left}})

    async def _reconcile(self, job: dict[str, Any]) -> None:
        tool = self._registry.get(job["tool_name"])
        if not isinstance(tool, BackgroundTool):
            await self._fail(job, f"The tool that runs {job['job_type']} jobs is not available.")
            return
        if job["status"] == JobStatus.PENDING.value:
            await self._start_pending(job, tool)
            return
        try:
            poll = await tool.poll(job["upstream_job_id"])
        except Exception as exc:
            count = self._failures.get(job["id"], 0) + 1
            self._failures[job["id"]] = count
            since = self._unreachable_since.setdefault(job["id"], self.clock())
            if count == 1:
                logger.warning("Polling job %s failed (will retry): %s", job["id"], exc)
            if not tool.resumable:
                if count >= MAX_POLL_FAILURES:
                    await self._fail(job, f"Lost contact with the service running this job: {exc}")
                return
            # Measured in time, not polls: an unreachable host can take a full timeout per poll.
            down_s = self.clock() - since
            if down_s >= 3 * RESUMABLE_OUTAGE_S:
                await self._fail(job, f"Lost contact with the service running this job for over "
                                      f"{3 * RESUMABLE_OUTAGE_S / 60:.0f} min, and it could not be resumed: {exc}")
            elif down_s >= RESUMABLE_OUTAGE_S:
                await self._resume(job, tool, f"Lost contact with the service running this job: {exc}.",
                                   retry_on_error=True)
            return
        self._failures.pop(job["id"], None)
        self._unreachable_since.pop(job["id"], None)
        await self._stop_superseded(job, tool)

        resumed = ((job.get("result") or {}).get("resume") or {}).get("warnings") or []
        progress = {**poll.progress, "warnings": [*resumed, *poll.warnings]}
        if poll.status == "missing":
            if tool.resumable:
                await self._resume(job, tool, "The service no longer had this job (it restarted).")
            else:
                await self._fail(job, "The service no longer has this job (it probably restarted). Run it again.",
                                 progress=job.get("progress"))
        elif poll.status in ("queued", "running"):
            status = JobStatus.RUNNING if poll.status == "running" else JobStatus.QUEUED_UPSTREAM
            await self._store.update(job["id"], status=status, progress=progress)
            if status == JobStatus.RUNNING and job["status"] != JobStatus.RUNNING.value:
                job_telemetry.queued(job)
            await self._collect_partial(job, tool, poll)
        elif poll.status == "failed":
            await self._fail(job, poll.error or "The job failed without a reason.", progress=progress)
        elif poll.status == "cancelled":
            self._failures.pop(job["id"], None)
            await self._store.update(job["id"], status=JobStatus.CANCELLED, progress=progress,
                                     error=poll.error or "Cancelled.")
            job_telemetry.finished(job, "cancelled", progress, poll.error or "Cancelled.")
        elif poll.status == "completed":
            await self._collect(job, tool, poll, progress)
        else:
            logger.warning("Job %s: unknown upstream status %r", job["id"], poll.status)

    async def _collect_partial(self, job: dict[str, Any], tool: BackgroundTool, poll: JobPoll) -> None:
        """Store what a running job has already finished (MDsm chunks), under the collect lease."""
        if type(tool).collect_partial is BackgroundTool.collect_partial:
            return
        if not await self._store.claim(job["id"], self.owner, COLLECT_LEASE_S):
            return
        try:
            async with self._storage_scope(job["session_id"]) as storage:
                fields = await tool.collect_partial(job, storage, poll)
        except Exception as exc:  # the next tick tries again; the final collect stores the rest
            logger.warning("Storing finished parts of job %s failed (will retry): %s", job["id"], exc)
            return
        finally:
            await self._store.claim(job["id"], self.owner, POLL_LEASE_S)
        if fields:
            await self._store.update(job["id"], result={**(job.get("result") or {}), **fields})

    async def _collect(self, job: dict[str, Any], tool: BackgroundTool, poll: JobPoll,
                       progress: dict[str, Any]) -> None:
        # Exactly once: the lease (extended to cover a long upload) keeps other
        # replicas off this job, and it leaves the active set in this same tick.
        if not await self._store.claim(job["id"], self.owner, COLLECT_LEASE_S):
            return
        finalizing_progress = {
            **progress,
            "phase": "finalizing",
            "fraction": min(float(progress.get("fraction") or 0.95), 0.98),
        }
        await self._store.update(
            job["id"],
            status=JobStatus.RUNNING,
            progress=finalizing_progress,
        )
        try:
            with job_telemetry.job_span("job.collect", job) as span:
                async with self._tool_context(job["session_id"]) as storage:
                    result = await tool.collect(job, storage, poll)
                span.set_attribute("job.artifacts", len([r for r in result.get("artifact_refs") or [] if r]))
        except Exception as exc:
            logger.warning("Collecting job %s failed: %s", job["id"], exc)
            latest = await self._store.get(job["id"])
            if latest is not None and latest["status"] == JobStatus.CANCELLED.value:
                return
            await self._fail(job, f"The job finished but its outputs could not be stored: {exc}", finalizing_progress)
            return
        latest = await self._store.get(job["id"])
        if latest is not None and latest["status"] == JobStatus.CANCELLED.value:
            return
        completed_progress = {**progress, "phase": "completed", "fraction": 1.0}
        await self._store.update(job["id"], status=JobStatus.COMPLETED, progress=completed_progress, result=result)
        job_telemetry.finished(job, "completed", completed_progress)
