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

"""End every session's data and bring durable schema to Alembic head.

Run once per deploy, not per API process: ``python -m api.db.reset``. The
Makefile's start targets and the Helm pre-upgrade hook do. Clears the
ephemeral tables (jobs, artifacts, candidates, conversations, turns, messages,
findings, compactions), runs ``ensure_schema()`` (including ``alembic upgrade
head`` for durable tables), empties every object under the blob store's
``sessions/`` prefix, and asks the md service to cancel jobs that no session
can collect any more.
"""

from __future__ import annotations

import asyncio
import logging
import os

logger = logging.getLogger(__name__)

SESSIONS_PREFIX = "sessions/"

# Session-scoped Redis key prefixes cleared on a full ephemeral reset so stale
# browser tabs cannot keep an ownership token after Postgres and S3 were wiped.
# Deliberately excludes shared caches (e.g. aevom:msa:*) and OpenShell spares.
REDIS_SESSION_PATTERNS: tuple[str, ...] = (
    "aevom:session_owner:*",
    "sel:*",
    "storage:*",
    "budget:*",
    "skill:*",
    "skill_tools:*",
    "secret:*",
    "nim:*",
    "mcp:*",
)
_REDIS_DELETE_BATCH = 500


async def _clear_blobs() -> None:
    from api.storage.blobs import configured_blob_backend

    backend = configured_blob_backend()
    if backend is None:
        return
    try:
        await backend.ensure_ready()
        deleted = await backend.delete_prefix(SESSIONS_PREFIX)
    except Exception as exc:
        # On the first deploy with a bundled store the store does not exist yet,
        # so there is nothing to clear. Otherwise objects left now are deleted
        # by the age backstop (AEVOM_BLOB_MAX_AGE_HOURS); failing here would
        # block the deploy instead.
        logger.warning("Could not clear the blob store's %s prefix: %s", SESSIONS_PREFIX, exc)
        return
    logger.info("Deleted %d session objects from the blob store", deleted)


async def _cancel_md_jobs() -> None:
    url = os.environ.get("MD_SERVICE_URL", "").split(",")[0].strip().rstrip("/")
    if not url:
        return
    import httpx

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(f"{url}/jobs/cancel-all")
        logger.info("md service cancelled %s job(s)", response.json().get("cancelled", "?"))
    except Exception as exc:  # the md service may not be up yet; its jobs then die with it
        logger.info("Could not ask the md service to cancel its jobs: %s", exc)


async def _clear_redis_sessions() -> int:
    if not os.environ.get("REDIS_URL"):
        return 0
    try:
        from api.redis import get_redis

        redis = get_redis()
    except (RuntimeError, ImportError):
        return 0

    deleted = 0
    try:
        for pattern in REDIS_SESSION_PATTERNS:
            batch: list[str] = []
            async for key in redis.scan_iter(match=pattern, count=_REDIS_DELETE_BATCH):
                batch.append(key)
                if len(batch) >= _REDIS_DELETE_BATCH:
                    deleted += int(await redis.delete(*batch))
                    batch.clear()
            if batch:
                deleted += int(await redis.delete(*batch))
    except Exception as exc:
        logger.warning("Could not clear Redis session keys: %s", exc)
        return deleted
    if deleted:
        logger.info("Deleted %d session key(s) from Redis", deleted)
    return deleted


async def reset_ephemeral() -> None:
    from .config import drop_ephemeral_tables, ensure_schema

    await drop_ephemeral_tables()
    await ensure_schema()
    await _clear_blobs()
    await _clear_redis_sessions()
    await _cancel_md_jobs()
    logger.info("Ephemeral state reset")


async def _main() -> None:
    from api.redis import close_redis

    from .config import close_db

    try:
        await reset_ephemeral()
    finally:
        await close_redis()
        await close_db()


if __name__ == "__main__":
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO").upper())
    asyncio.run(_main())
