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

"""FastAPI service for OpenMM molecular dynamics.

Endpoints:
- ``/health`` -- liveness
- ``/info`` -- OpenMM version, platforms, and the GPU a job would use
- ``/defaults`` -- md_defaults.yaml, the source of every default
- ``POST /jobs`` -- submit a job; returns at once with its id
- ``GET /jobs/{id}`` -- status, progress, warnings, resolved parameters
- ``GET /jobs/{id}/latest-frame`` -- the most recent frame as PDB, while running or after
- ``GET /jobs/{id}/outputs/{name}`` -- an output file. MDeq: topology (PDB), trajectory (DCD), state (CSV),
  system (PDB), checkpoint (XML). MDsm: topology, checkpoint, viewing and viewing_topology, and per chunk
  chunk_NNN (XTC), chunk_NNN_state (XML) and chunk_NNN_log (CSV), each as soon as its chunk is finished
- ``POST /jobs/{id}/upload`` -- PUT outputs to presigned blob-store URLs
- ``POST /jobs/{id}/cancel``, ``POST /jobs/cancel-all`` -- stop jobs
- ``DELETE /jobs/{id}`` -- forget a finished job and its files once the backend has stored them

Jobs run in the background on one worker thread; the backend polls.
"""

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
import openmm
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field, ValidationError

from . import engine as engines
from .defaults import DEFAULTS_PATH, load_defaults, resolve, resolve_production
from .jobs import JobQueue
from .platform import available_platforms, describe_gpu, plugin_load_failures
from .runner import LATEST_FRAME, MAX_TRAJECTORY_BYTES

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
MAX_STRUCTURE_BYTES = 20 * 1024 * 1024
MAX_STATE_BYTES = 64 * 1024 * 1024


class HealthCheckFilter(logging.Filter):
    """Suppress health check access logs unless LOG_LEVEL is DEBUG."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "/health" in message and "GET" in message:
            return LOG_LEVEL == "DEBUG"
        return True


logging.basicConfig(level=getattr(logging, LOG_LEVEL, logging.INFO))
logging.getLogger("uvicorn.access").addFilter(HealthCheckFilter())

app = FastAPI(title="Aevom MD Service", version="0.1.0")
_queue: Optional[JobQueue] = None


def jobs() -> JobQueue:
    global _queue
    if _queue is None:
        _queue = JobQueue()
    return _queue


@lru_cache(maxsize=1)
def _gpu() -> dict[str, str]:
    return describe_gpu()


class ResumeFrom(BaseModel):
    """Where a resubmitted MDsm starts: after the last chunk the backend stored."""

    start_chunk: int = Field(ge=0)
    start_step: int = Field(ge=0)
    # Chunks written before the resume, name -> presigned GET URL, for the viewing build.
    earlier_chunks: dict[str, str] = Field(default_factory=dict)


class LigandSpec(BaseModel):
    """A ligand: a posed SDF with hydrogens and bond orders, or a residue of the structure plus a template
    (a SMILES or an SDF molblock; ``smiles`` is the older name for a SMILES template)."""

    sdf: Optional[str] = Field(default=None, max_length=MAX_STRUCTURE_BYTES)
    name: Optional[str] = None
    resname: Optional[str] = Field(default=None, max_length=3)
    chain: Optional[str] = Field(default=None, max_length=4)
    resnum: Optional[int] = None
    template: Optional[str] = Field(default=None, max_length=MAX_STRUCTURE_BYTES)
    smiles: Optional[str] = Field(default=None, max_length=4000)


class SubmitRequest(BaseModel):
    job_type: Literal["MDeq", "MDsm"] = "MDeq"
    # MDeq: the structure to prepare. MDsm: the prepared system (an MDeq's system.pdb).
    structure_pdb: str = Field(min_length=1, max_length=MAX_STRUCTURE_BYTES)
    parameters: dict[str, Any] = Field(default_factory=dict)
    duration_ps: Optional[float] = Field(default=None, gt=0)
    seed: Optional[int] = Field(default=None, ge=1, lt=2**31)
    # What the caller's storage can take; the service's own ceiling still applies.
    max_trajectory_bytes: Optional[int] = Field(default=None, gt=0)
    # MDsm only.
    state_xml: Optional[str] = Field(default=None, max_length=MAX_STATE_BYTES)
    duration_ns: Optional[float] = Field(default=None, gt=0)
    trajectory_interval_ps: Optional[float] = Field(default=None, gt=0)
    allow_cpu_long_run: bool = False
    resume_from: Optional[ResumeFrom] = None
    # MDeq: ligands and optional cofactors (ATP, NAD, SAH, ...) to parametrize.
    # MDsm: the MDeq's ligands.sdf (charges included).
    ligands: list[LigandSpec] = Field(default_factory=list, max_length=8)
    cofactors: list[LigandSpec] = Field(default_factory=list, max_length=4)
    ligands_sdf: Optional[str] = Field(default=None, max_length=MAX_STRUCTURE_BYTES)


class GistAnalyzeRequest(BaseModel):
    topology_pdb: str = Field(min_length=10, max_length=MAX_STRUCTURE_BYTES)
    trajectory_base64: Optional[str] = Field(default=None, min_length=8)
    trajectory_url: Optional[str] = Field(default=None, min_length=8)
    trajectory_format: Literal["xtc", "dcd", "pdb"] = "xtc"
    center_x: float
    center_y: float
    center_z: float
    box_size_a: float = Field(default=16.0, ge=6.0, le=32.0)
    spacing_a: float = Field(default=0.5, ge=0.25, le=2.0)
    temperature_k: float = Field(default=300.0, ge=100.0, le=500.0)
    water_model: str = "tip3pfb"
    gO_threshold: float = Field(default=2.0, ge=1.0, le=20.0)
    prmtop_text: Optional[str] = None
    prmtop_url: Optional[str] = None
    non_orthorhombic: bool = True
    allow_approximate_enthalpy: bool = False


class GistCompareRequest(BaseModel):
    on_target_ccp4_base64: str = Field(min_length=16)
    off_target_ccp4_base64: str = Field(min_length=16)
    on_target_pdb: Optional[str] = None
    off_target_pdb: Optional[str] = None
    ddg_threshold_kcal_mol: float = Field(default=1.5, ge=0.2, le=10.0)


class InteractionsAnalyzeRequest(BaseModel):
    topology_pdb: str = Field(min_length=10, max_length=MAX_STRUCTURE_BYTES)
    trajectory_base64: Optional[str] = Field(default=None, min_length=8)
    trajectory_url: Optional[str] = Field(default=None, min_length=8)
    trajectory_format: Literal["xtc", "dcd", "pdb"] = "xtc"
    ligand_resname: Optional[str] = None
    ligand_sdf: Optional[str] = Field(default=None, max_length=MAX_STRUCTURE_BYTES)
    stride: int = Field(default=1, ge=1, le=1000)
    min_occupancy: float = Field(default=0.05, ge=0.0, le=1.0)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
async def info() -> dict[str, Any]:
    return {
        "openmm_version": openmm.__version__,
        "cupotential": engines.available(),
        "platforms": available_platforms(),
        "plugin_load_failures": plugin_load_failures(),
        "gpu": _gpu() or None,
        "cuda_device_index": os.environ.get("MD_CUDA_DEVICE_INDEX") or None,
        "max_trajectory_bytes": MAX_TRAJECTORY_BYTES,
    }


@app.get("/defaults")
async def defaults() -> dict[str, Any]:
    return {"path": DEFAULTS_PATH.name, "defaults": load_defaults()}


@app.post("/jobs", status_code=202)
async def submit(request: SubmitRequest) -> dict[str, Any]:
    try:
        if request.job_type == "MDsm":
            if not request.state_xml:
                raise ValueError("an MDsm needs state_xml (the state to continue from)")
            params = resolve_production(request.parameters, request.duration_ns, request.trajectory_interval_ps)
        else:
            params = resolve(request.parameters, request.duration_ps)
        all_ligs = list(request.ligands) + list(request.cofactors)
        if (all_ligs or request.ligands_sdf) and not params.explicit:
            raise ValueError("protein-ligand systems need explicit solvent; implicit solvent with ligands is "
                             "not supported")
        for ligand in all_ligs:
            if not ligand.sdf and not (ligand.resname and (ligand.template or ligand.smiles)):
                raise ValueError("each ligand/cofactor needs sdf, or resname and a template")
    except (ValueError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid parameters: {exc}") from exc
    if request.job_type == "MDsm":
        ligands = [{"sdf": request.ligands_sdf}] if request.ligands_sdf else []
    else:
        ligands = [ligand.model_dump(exclude_none=True) for ligand in all_ligs]
    job = jobs().submit(request.job_type, request.structure_pdb, params, request.seed,
                        max_trajectory_bytes=request.max_trajectory_bytes, state_xml=request.state_xml,
                        allow_cpu_long_run=request.allow_cpu_long_run,
                        resume_from=request.resume_from.model_dump() if request.resume_from else None,
                        ligands=ligands)
    return {**job.to_dict(), "queue_position": jobs().queue_position(job.id)}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    snapshot = jobs().snapshot(job_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="No such job")
    snapshot["queue_position"] = jobs().queue_position(job_id)
    return snapshot


@app.get("/jobs/{job_id}/latest-frame")
async def latest_frame(job_id: str) -> PlainTextResponse:
    job = jobs().get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="No such job")
    path = job.workdir / LATEST_FRAME
    if not path.exists():
        raise HTTPException(status_code=404, detail="No frame yet")
    return PlainTextResponse(path.read_text(), media_type="chemical/x-pdb")


@app.post("/jobs/cancel-all")
async def cancel_all() -> dict[str, int]:
    """Cancel every unfinished job. The backend's session reset calls this."""
    return {"cancelled": jobs().cancel_all()}


@app.post("/jobs/{job_id}/cancel")
async def cancel(job_id: str) -> dict[str, Any]:
    """Cancel a job: at once if queued, at its next progress check if running."""
    if jobs().cancel(job_id) is None:
        raise HTTPException(status_code=404, detail="No such job")
    return jobs().snapshot(job_id)


class UploadRequest(BaseModel):
    """Presigned PUT URLs, one per output name (see GET /jobs/{id}/outputs/{name})."""

    urls: dict[str, str] = Field(min_length=1)


@app.post("/jobs/{job_id}/upload")
async def upload_outputs(job_id: str, request: UploadRequest) -> dict[str, Any]:
    """PUT a finished job's outputs to the given presigned URLs, streaming from disk.

    The backend issues the URLs (scoped to this job's keys in the blob store),
    so this service never holds store credentials and large trajectories never
    pass through the backend.
    """
    job = jobs().get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="No such job")
    unknown = sorted(name for name in request.urls if job.output_path(name) is None)
    if unknown:
        raise HTTPException(status_code=400, detail=f"Unknown outputs {unknown}")
    unready = sorted(name for name in request.urls if not job.output_ready(name))
    if unready:
        raise HTTPException(status_code=409, detail=f"Job is {job.status}; {unready} not finished yet")
    sizes: dict[str, int] = {}
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, write=600.0)) as client:
        for name, url in request.urls.items():
            path = job.output_path(name)
            size = path.stat().st_size
            response = await client.put(url, content=_file_chunks(path), headers={"Content-Length": str(size)})
            if response.status_code >= 300:
                raise HTTPException(
                    status_code=502,
                    detail=f"The blob store refused {name} ({response.status_code}): {response.text[:300]}",
                )
            sizes[name] = size
    return {"sizes": sizes}


async def _file_chunks(path, chunk_size: int = 1024 * 1024):
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            yield chunk


@app.get("/jobs/{job_id}/outputs/{name}")
async def output(job_id: str, name: str) -> FileResponse:
    job = jobs().get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="No such job")
    path = job.output_path(name)
    if path is None:
        raise HTTPException(status_code=404, detail=f"Unknown output '{name}'")
    if not job.output_ready(name):
        raise HTTPException(status_code=409, detail=f"Job is {job.status}; outputs exist once it completes")
    return FileResponse(path, media_type="application/octet-stream")


@app.delete("/jobs/{job_id}")
async def delete_job(job_id: str) -> dict[str, bool]:
    """Forget a finished job and its files; the backend calls this once it has stored the outputs."""
    deleted = jobs().delete(job_id)
    if deleted is None:
        raise HTTPException(status_code=404, detail="No such job")
    if not deleted:
        raise HTTPException(status_code=409, detail="The job is still running; cancel it first")
    return {"deleted": True}


async def _stream_url_to_path(url: str, dest: Path, max_bytes: int = MAX_TRAJECTORY_BYTES) -> None:
    """Stream a presigned HTTP(S) blob directly to disk without buffering the full trajectory in RAM."""
    written = 0
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, read=600.0)) as client:
        async with client.stream("GET", url) as resp:
            if resp.status_code >= 300:
                body = (await resp.aread())[:300].decode("utf-8", errors="replace")
                raise HTTPException(
                    status_code=502,
                    detail=f"Failed to download streamed artifact ({resp.status_code}): {body}",
                )
            with open(dest, "wb") as handle:
                async for chunk in resp.aiter_bytes(chunk_size=1024 * 1024):
                    written += len(chunk)
                    if written > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Streamed artifact exceeds limit ({max_bytes} bytes).",
                        )
                    handle.write(chunk)


@app.post("/analyze/gist")
async def analyze_gist(request: GistAnalyzeRequest) -> dict[str, Any]:
    """Compute thermodynamic GIST water free energies (dG = dE - TdS) and CCP4/DX maps."""
    import asyncio
    import base64
    import tempfile
    from pathlib import Path
    from .gist import compute_gist

    if not request.trajectory_url and not request.trajectory_base64:
        raise HTTPException(status_code=422, detail="Either trajectory_url or trajectory_base64 is required.")

    try:
        with tempfile.TemporaryDirectory(prefix="aevom_gist_req_") as tmp:
            tmp_dir = Path(tmp)
            traj_path: Optional[Path] = None
            traj_bytes: Optional[bytes] = None
            if request.trajectory_url:
                traj_path = tmp_dir / f"trajectory.{request.trajectory_format}"
                await _stream_url_to_path(request.trajectory_url, traj_path)
            else:
                traj_bytes = base64.b64decode(request.trajectory_base64 or "")

            prmtop_text = request.prmtop_text
            if not prmtop_text and request.prmtop_url:
                prmtop_file = tmp_dir / "system.prmtop"
                await _stream_url_to_path(request.prmtop_url, prmtop_file, max_bytes=200 * 1024 * 1024)
                prmtop_text = prmtop_file.read_text(encoding="utf-8", errors="replace")

            return await asyncio.to_thread(
                compute_gist,
                request.topology_pdb,
                traj_bytes,
                request.trajectory_format,
                (request.center_x, request.center_y, request.center_z),
                box_size_a=request.box_size_a,
                spacing_a=request.spacing_a,
                temperature_k=request.temperature_k,
                water_model=request.water_model,
                gO_threshold=request.gO_threshold,
                prmtop_text=prmtop_text,
                non_orthorhombic=request.non_orthorhombic,
                allow_approximate_enthalpy=request.allow_approximate_enthalpy,
                trajectory_path=traj_path,
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/analyze/gist-compare")
async def analyze_gist_compare(request: GistCompareRequest) -> dict[str, Any]:
    """Compute differential paralog GIST ddG = dG_on - dG_off and selectivity hotspots."""
    import asyncio
    import base64
    from .gist import compare_gist_maps

    try:
        on_bytes = base64.b64decode(request.on_target_ccp4_base64)
        off_bytes = base64.b64decode(request.off_target_ccp4_base64)
        return await asyncio.to_thread(
            compare_gist_maps,
            on_bytes,
            off_bytes,
            on_target_pdb=request.on_target_pdb,
            off_target_pdb=request.off_target_pdb,
            ddg_threshold_kcal_mol=request.ddg_threshold_kcal_mol,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/analyze/interactions")
async def analyze_interactions(request: InteractionsAnalyzeRequest) -> dict[str, Any]:
    """Compute ProLIF protein-ligand interaction frequencies and dynamic water bridges."""
    import asyncio
    import base64
    import tempfile
    from pathlib import Path
    from .interactions import analyze_trajectory_interactions

    if not request.trajectory_url and not request.trajectory_base64:
        raise HTTPException(status_code=422, detail="Either trajectory_url or trajectory_base64 is required.")

    try:
        with tempfile.TemporaryDirectory(prefix="aevom_prolif_req_") as tmp:
            tmp_dir = Path(tmp)
            traj_path: Optional[Path] = None
            traj_bytes: Optional[bytes] = None
            if request.trajectory_url:
                traj_path = tmp_dir / f"trajectory.{request.trajectory_format}"
                await _stream_url_to_path(request.trajectory_url, traj_path)
            else:
                traj_bytes = base64.b64decode(request.trajectory_base64 or "")

            return await asyncio.to_thread(
                analyze_trajectory_interactions,
                request.topology_pdb,
                traj_bytes,
                request.trajectory_format,
                ligand_resname=request.ligand_resname,
                ligand_sdf=request.ligand_sdf,
                stride=request.stride,
                min_occupancy=request.min_occupancy,
                trajectory_path=traj_path,
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
