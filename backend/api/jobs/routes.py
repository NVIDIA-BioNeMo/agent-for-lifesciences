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

"""Background-job routes for the Task strip and the viewer.

None of these sit behind AEVOM_FEAT_STORAGE_ACCESS_API: like the artifact
listing they are core UI, and they serve only what a job of the caller's own
session produced -- its state, its latest frame, and its two output files --
never an arbitrary artifact reference.
"""

from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any, Literal, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from api.auth.deps import get_scoped_storage, require_owned_session
from api.db.models import JobStatus
from api.storage import (
    ArtifactNotFoundError,
    InvalidReferenceError,
    SessionScopedStorage,
)
from api.storage.http import stream_artifact

router = APIRouter(prefix="/api/jobs", tags=["jobs"])

_store = None
_registry = None

# The stream re-reads the store rather than listening for changes, so it works
# on whichever replica the browser reached, with no pub/sub between them.
STREAM_POLL_S = 2.0
STREAM_KEEPALIVE_S = 15.0

TASK_FIELDS = ("id", "tool_name", "job_type", "status", "progress", "error", "result", "created_at", "updated_at")
JOB_FILES = {"topology": "topology_ref", "trajectory": "trajectory_ref"}


def job_store():
    global _store
    if _store is None:
        from api.jobs.store import SqlJobStore

        _store = SqlJobStore()
    return _store


def tool_registry():
    if _registry is not None:
        return _registry
    from api.tools.registry import get_registry

    return get_registry()


async def _owned_background_job(job_id: str, session_id: str) -> dict[str, Any]:
    job = await job_store().get(job_id)
    if job is None or job.get("session_id") != session_id or not job.get("job_type"):
        raise HTTPException(status_code=404, detail="Job not found")
    return job


async def _task_list(session_id: str) -> list[dict[str, Any]]:
    jobs = await job_store().list_for_session(session_id, limit=20)
    return [{key: job.get(key) for key in TASK_FIELDS} for job in jobs if job.get("job_type")]


@router.get("")
async def list_background_jobs(session_id: str = Depends(require_owned_session)):
    """The caller's background jobs, newest first."""
    return {"jobs": await _task_list(session_id)}


@router.get("/stream")
async def stream_background_jobs(request: Request, session_id: str = Depends(require_owned_session)):
    """Server-sent events: the same list as ``GET /api/jobs``, pushed whenever it changes."""

    async def events():
        last, quiet_s = None, 0.0
        while not await request.is_disconnected():
            payload = json.dumps({"jobs": await _task_list(session_id)}, default=str)
            if payload != last:
                last, quiet_s = payload, 0.0
                yield f"event: jobs\ndata: {payload}\n\n"
            elif quiet_s >= STREAM_KEEPALIVE_S:
                quiet_s = 0.0
                yield ": keepalive\n\n"
            await asyncio.sleep(STREAM_POLL_S)
            quiet_s += STREAM_POLL_S

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/{job_id}/cancel")
async def cancel_job(job_id: str, session_id: str = Depends(require_owned_session)):
    """Cancel one of the caller's queued or running jobs (the Task strip's Cancel)."""
    from api.jobs.manager import cancel_background_job

    job = await cancel_background_job(await _owned_background_job(job_id, session_id), job_store(), tool_registry())
    return {key: job.get(key) for key in TASK_FIELDS}


@router.get("/{job_id}/latest-frame")
async def get_job_latest_frame(job_id: str, session_id: str = Depends(require_owned_session)):
    """The most recent frame of a background job, as PDB, from its service."""
    job = await _owned_background_job(job_id, session_id)
    latest_frame = getattr(tool_registry().get(job["tool_name"]), "latest_frame", None)
    if latest_frame is None:
        raise HTTPException(status_code=404, detail="This job has no frames to show")
    pdb = await latest_frame(job["upstream_job_id"])
    if pdb is None:
        raise HTTPException(status_code=404, detail="No frame yet")
    return Response(content=pdb, media_type="chemical/x-pdb")


@router.get("/{job_id}/files/{kind}")
async def get_job_file(
    job_id: str,
    kind: str,
    storage: SessionScopedStorage = Depends(get_scoped_storage),
    range_header: Annotated[Optional[str], Header(alias="Range")] = None,
):
    """A finished job's topology or trajectory, streamed (single ``Range`` honoured)."""
    if kind not in JOB_FILES:
        raise HTTPException(status_code=404, detail=f"Unknown file '{kind}'")
    job = await _owned_background_job(job_id, storage.session_id)
    reference = (job.get("result") or {}).get(JOB_FILES[kind])
    if job.get("status") != JobStatus.COMPLETED.value or not reference:
        raise HTTPException(status_code=409, detail="The job has not finished")
    try:
        return await stream_artifact(storage, reference, range_header)
    except (ArtifactNotFoundError, InvalidReferenceError):
        raise HTTPException(status_code=404, detail="The job's output is no longer stored")


class SaveDockPoseRequest(BaseModel):
    compound: str = Field(..., min_length=1, description="Compound identifier to save")
    chunk_index: Optional[int] = Field(
        default=None,
        ge=0,
        description="Optional chunk index hint while the DockLib job is running",
    )


@router.get("/{job_id}/dock-preview")
async def get_job_dock_preview(
    job_id: str,
    after: int = Query(default=-1, ge=-1),
    include_receptor: bool = Query(default=False),
    mode: Literal["live", "ranked"] = Query(default="live"),
    limit: int = Query(default=100, ge=1, le=500),
    storage: SessionScopedStorage = Depends(get_scoped_storage),
):
    """Incremental sampled poses (while running) or ranked poses (once completed) for a DockLib job."""
    from api.tools.dock_library import DockLibraryTool

    job = await _owned_background_job(job_id, storage.session_id)
    if job.get("job_type") != "DockLib":
        raise HTTPException(status_code=404, detail="This job does not provide docking pose previews")
    try:
        return await DockLibraryTool.get_dock_preview(
            job,
            storage,
            after=after,
            include_receptor=include_receptor,
            mode=mode,
            limit=limit,
        )
    except (ArtifactNotFoundError, InvalidReferenceError) as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/{job_id}/save-pose")
async def save_job_dock_pose(
    job_id: str,
    body: SaveDockPoseRequest,
    storage: SessionScopedStorage = Depends(get_scoped_storage),
):
    """Save one docked pose from a running or completed DockLib job as a permanent SDF artifact."""
    from api.tools.dock_library import DockLibraryTool

    job = await _owned_background_job(job_id, storage.session_id)
    if job.get("job_type") != "DockLib":
        raise HTTPException(status_code=404, detail="This job does not provide docking poses to save")
    try:
        return await DockLibraryTool.save_dock_pose(
            job,
            storage,
            compound=body.compound,
            chunk_index=body.chunk_index,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except (ArtifactNotFoundError, InvalidReferenceError) as exc:
        raise HTTPException(status_code=404, detail=str(exc))
