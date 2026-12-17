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

"""FastAPI server for the GNINA CNN rescoring & docking microservice."""

from __future__ import annotations

import asyncio
import os

from fastapi import FastAPI

from .models import (
    DockRequest,
    DockResponse,
    HealthResponse,
    InfoResponse,
    RescoreRequest,
    RescoreResponse,
)
from .scoring import detect_gnina, dock_ligand, rescore_poses

app = FastAPI(
    title="Aevom GNINA Service",
    description="CNN pose rescoring, local minimization, and flexible docking via GNINA v1.3.2.",
    version="1.0.0",
)

_MAX_CONCURRENT = max(1, int(os.environ.get("GNINA_MAX_CONCURRENT_JOBS", "1")))
_SEMAPHORE = asyncio.Semaphore(_MAX_CONCURRENT)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    info = await asyncio.to_thread(detect_gnina)
    return HealthResponse(
        status="healthy" if info.available else "degraded",
        gnina_available=info.available,
        gnina_version=info.version,
        gpu_available=info.gpu_available,
        device_default=info.device_default,
    )


@app.get("/info", response_model=InfoResponse)
async def info() -> InfoResponse:
    rt = await asyncio.to_thread(detect_gnina)
    return InfoResponse(
        gnina_available=rt.available,
        gnina_version=rt.version,
        gnina_binary=rt.binary,
        gpu_available=rt.gpu_available,
        gpu_name=rt.gpu_name,
        device_default=rt.device_default,
        max_concurrent_jobs=_MAX_CONCURRENT,
    )


@app.post("/rescore", response_model=RescoreResponse)
async def rescore(request: RescoreRequest) -> RescoreResponse:
    async with _SEMAPHORE:
        result = await asyncio.to_thread(rescore_poses, request)
    return RescoreResponse(
        success=result.success,
        poses=result.poses,
        rescored_sdf=result.output_sdf,
        cnn_model=request.cnn_model,
        minimized=request.minimize,
        gpu_accelerated=result.gpu_accelerated,
        runtime_seconds=result.runtime_seconds,
        warnings=result.warnings,
        error=result.error,
    )


@app.post("/dock", response_model=DockResponse)
async def dock(request: DockRequest) -> DockResponse:
    async with _SEMAPHORE:
        result = await asyncio.to_thread(dock_ligand, request)
    return DockResponse(
        success=result.success,
        poses=result.poses,
        docked_sdf=result.output_sdf,
        cnn_model=request.cnn_model,
        cnn_scoring=request.cnn_scoring,
        gpu_accelerated=result.gpu_accelerated,
        runtime_seconds=result.runtime_seconds,
        warnings=result.warnings,
        error=result.error,
    )
