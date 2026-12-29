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

"""FastAPI service for retrosynthetic route search.

Wraps AiZynthFinder behind the request/response shape the other Aevom services
use: JSON in, JSON out, ``success`` plus ``error`` rather than HTTP status codes
for domain failures.

Endpoints:
- GET  /health - liveness: the process is up, and whether the models loaded
- GET  /ready  - readiness: 503 until a search would actually run
- GET  /config - what models and catalogs are configured
- POST /plan   - route search for a batch of SMILES

Unlike the ADMET service this one does not load eagerly by default. The models
are an optional mount; a deployment without them should start, stay up, and say
so at /ready, because the tool in front of it degrades out of the catalog rather
than failing calls.

Note what eager loading costs when it is switched on, as the compose overlay
does: the load runs in the startup event, so uvicorn accepts no connections
until it finishes and /health is unreachable -- not merely degraded -- for the
45-70 seconds the policy networks and the 663 MB stock file take. Measured, not
estimated. The compose healthcheck allows 180s of start_period for it.

Searches run in a worker thread. AiZynthFinder is synchronous and CPU-bound, and
running it on the event loop would block /health for the length of the search,
which is exactly when an orchestrator decides the container is dead.
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .planner import ModelUnavailableError, get_planner

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

# A route search is tens of seconds per molecule, so the batch ceiling here is
# far below the 256 the property services take. Eight molecules at the default
# 30-second budget is a four-minute request, which is already at the limit of
# what should happen inside one tool call.
MAX_BATCH = int(os.environ.get("RETROSYNTH_MAX_BATCH", 8))


class HealthCheckFilter(logging.Filter):
    """Keep health check heartbeats out of the log unless debugging."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "/health" in message and "GET" in message:
            return LOG_LEVEL == "DEBUG"
        return True


logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
logging.getLogger("uvicorn.access").addFilter(HealthCheckFilter())

# Off by default, unlike the ADMET service: loading pulls a gigabyte of policy
# network into memory, and a deployment that mounted no models should not spend
# the boot time discovering that.
EAGER_LOAD = os.environ.get("RETROSYNTH_EAGER_LOAD", "false").lower() in (
    "true",
    "1",
    "yes",
)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the models at boot when asked to.

    Eager loading blocks here, so uvicorn accepts no connections for the 45-70s
    the policy network takes to load; that is the trade RETROSYNTH_EAGER_LOAD
    buys, and it is why the default is off.
    """
    if EAGER_LOAD:
        try:
            get_planner().ready()
        except Exception:  # noqa: BLE001 - a failed warm-up must not kill the boot
            logger.exception("Startup model load failed")
    else:
        logger.info("RETROSYNTH_EAGER_LOAD is off; the models load on first search")
    yield


app = FastAPI(
    title="Retrosynthesis Service",
    description="Retrosynthetic route search using AiZynthFinder",
    version="1.0.0",
    lifespan=lifespan,
)


class PlanRequest(BaseModel):
    """Request model for route search."""

    smiles: list[str] = Field(
        ..., description="SMILES strings to plan routes for. Order is preserved."
    )
    time_limit_s: Optional[float] = Field(
        default=None,
        description="Per-molecule search budget in seconds. Clamped to the "
        "service maximum; omit for the default.",
    )


class PlanResponse(BaseModel):
    """Response model for route search."""

    success: bool
    results: list[dict[str, Any]] = Field(default_factory=list)
    # SMILES the search could not be run for, each with the reason. Reported
    # rather than dropped: a caller planning eight molecules needs to know
    # which one never ran, and why.
    failed: list[dict[str, str]] = Field(default_factory=list)
    error: Optional[str] = None


@app.get("/health")
async def health():
    """Health check, including model load state."""
    planner = get_planner()
    present = planner.config_present()
    return {
        "status": "healthy" if present else "degraded",
        "service": "retrosynth",
        "models_present": present,
        "error": planner.load_error(),
    }


@app.get("/ready")
async def ready():
    """Readiness check: 503 until a search would run."""
    planner = get_planner()
    if planner.ready():
        return {"status": "ready", "service": "retrosynth"}
    return JSONResponse(
        status_code=503,
        content={
            "status": "unavailable",
            "service": "retrosynth",
            "error": planner.load_error()
            or (
                f"No AiZynthFinder config at {planner.config_path}. The "
                "retrosynthesis models are an optional download; see "
                "docs/retrosynthesis.md."
            ),
        },
    )


@app.get("/config")
async def config():
    """Report the configured models and catalogs."""
    return {"success": True, **get_planner().describe()}


@app.post("/plan", response_model=PlanResponse)
async def plan(request: PlanRequest) -> PlanResponse:
    """Search for synthetic routes to a batch of molecules."""
    smiles = [entry.strip() for entry in request.smiles if entry and entry.strip()]
    if not smiles:
        return PlanResponse(success=False, error="No SMILES strings were provided.")
    if len(smiles) > MAX_BATCH:
        return PlanResponse(
            success=False,
            error=(
                f"{len(smiles)} molecules exceeds the {MAX_BATCH} per request "
                f"limit. A route search is tens of seconds per molecule; split "
                f"the batch."
            ),
        )

    planner = get_planner()
    if not planner.ready():
        return PlanResponse(
            success=False,
            error=(
                planner.load_error()
                or f"The retrosynthesis models are not installed "
                f"({planner.config_path} is missing)."
            ),
        )

    results: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    for entry in smiles:
        try:
            # to_thread, not a direct call: the search is CPU-bound and
            # synchronous, and the event loop still has /health to answer.
            results.append(
                await asyncio.to_thread(planner.plan, entry, request.time_limit_s)
            )
        except ModelUnavailableError as exc:
            # The models went away mid-batch. Nothing after this will work
            # either, so stop rather than repeat the failure per molecule.
            return PlanResponse(success=False, results=results, error=str(exc))
        except Exception as exc:  # noqa: BLE001 - one bad molecule, not a bad batch
            logger.exception("Route search failed for %s", entry)
            failed.append({"smiles": entry, "error": str(exc)})

    return PlanResponse(success=True, results=results, failed=failed)
