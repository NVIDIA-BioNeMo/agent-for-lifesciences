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

"""Save a session to a state file, and load one into a new session.

``POST /api/session/{id}/state/export`` takes the browser's viewer state and
streams the file back. ``POST /api/session/import`` takes the file as the raw
request body (no multipart) and answers with the new session, bound to the
caller's owner token like one from ``POST /api/session/create``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any

from api.artifacts.routes import require_owned_valid_session
from api.auth.deps import get_session_ownership
from api.auth.ownership import SessionOwnership
from api.auth.session import claim_session
from api.db.config import get_session_factory
from api.storage.service import SessionQuotaExceededError
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from .export import StaleSessionExportError, build_export
from .importer import (
    MAX_VIEWER_BYTES,
    StateFileError,
    import_state,
    max_state_bytes,
    open_state,
    spool_upload,
)
from .version import format_version

logger = logging.getLogger(__name__)

STATE_FILES_ENABLED = os.getenv("AEVOM_FEAT_STATE_FILES", "true").lower() in ("true", "1")

router = APIRouter(prefix="/api/session", tags=["session-state"])


def state_config() -> dict[str, Any]:
    """What the browser needs to know about state files, published via ``/api/info``."""
    return {"version": format_version(), "max_bytes": max_state_bytes()}


def _require_enabled() -> None:
    if not STATE_FILES_ENABLED:
        raise HTTPException(status_code=404, detail="Saving and loading state is disabled")


def _redis_or_none():
    from api.redis import get_redis

    try:
        return get_redis()
    except RuntimeError as exc:
        logger.warning("Redis unavailable for session state: %s", exc)
        return None


def _parse_viewer(body: bytes) -> dict[str, Any] | None:
    if len(body) > MAX_VIEWER_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"The viewer state is larger than {MAX_VIEWER_BYTES / 2**20:.0f} MB.",
        )
    if not body:
        return None
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise HTTPException(status_code=400, detail="The request body is not JSON.")
    viewer = payload.get("viewer") if isinstance(payload, dict) else None
    if viewer is not None and not isinstance(viewer, dict):
        raise HTTPException(status_code=400, detail="'viewer' must be an object.")
    return viewer


@router.post("/{session_id}/state/export")
async def export_session_state(
    request: Request,
    session_id: str = Depends(require_owned_valid_session),
) -> StreamingResponse:
    """Stream ``session_id`` as a state file, with ``{"viewer": {...}}`` from the body in it."""
    _require_enabled()
    viewer = _parse_viewer(await request.body())
    session_factory = get_session_factory()
    try:
        async with session_factory() as db:
            export = await build_export(db, session_id, viewer, _redis_or_none())
    except StaleSessionExportError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    filename = f"aevom-{datetime.now(timezone.utc):%Y%m%d%H%M%S}.state"
    return StreamingResponse(
        export.stream(session_factory),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/import")
async def import_session_state(
    request: Request,
    response: Response,
    ownership: SessionOwnership = Depends(get_session_ownership),
) -> dict[str, Any]:
    """Load a state file (the raw body) into a new session owned by the caller."""
    _require_enabled()
    limit = max_state_bytes()
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"The state file is larger than the {limit / 2**20:.0f} MB this server accepts.",
        )

    try:
        spool = await spool_upload(request.stream(), limit)
    except StateFileError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
    try:
        loaded = await asyncio.to_thread(open_state, spool)
        session_id = str(uuid.uuid4())
        async with get_session_factory()() as db:
            result = await import_state(db, loaded, session_id, _redis_or_none())
    except StateFileError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
    except SessionQuotaExceededError as exc:
        raise HTTPException(status_code=413, detail=str(exc))
    finally:
        spool.close()

    token = await claim_session(request, response, ownership, session_id)
    logger.info(
        "Loaded state file (format %s, saved by %s) into session %s: %s",
        result.manifest.get("state_version"),
        result.manifest.get("app_version"),
        session_id,
        result.counts,
    )
    return {
        "session_id": session_id,
        "owner_token": token,
        "model_id": result.model_id,
        "viewer": result.viewer,
        "manifest": result.manifest,
        "counts": result.counts,
        "warnings": result.warnings,
    }
