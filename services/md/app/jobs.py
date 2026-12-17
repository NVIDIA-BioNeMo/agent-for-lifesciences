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


"""The md service's job queue: one worker thread, one simulation at a time.

One worker because one GPU runs one simulation well; a second concurrent run
would only halve the speed of both.

Each job keeps a ``job.json`` in its work directory, rewritten at every status
change, checkpoint and finished chunk. A process restart in the same container
(a dev hot reload, a crash) rescans the directory: finished jobs come back as
they were, an unfinished MDsm resumes from its latest local checkpoint under the
same id, and an unfinished MDeq starts again. A new container starts empty; the
backend then resubmits from the last chunk it stored (its reconciler's resume).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import secrets
import shutil
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import openmm

from . import engine as engines
from .defaults import MDParameters
from .production import LOCAL_CHECKPOINT, LOCAL_STATE, CpuLongRunRefused, ResumePoint, chunk_files, output_file, run_mdsm
from .runner import OUTPUT_FILES, JobCancelled, run_mdeq
from .tracing import RunTrace

logger = logging.getLogger(__name__)

WORK_DIR = Path(os.environ.get("MD_WORK_DIR", "/tmp/md-jobs"))
MAX_KEPT_JOBS = int(os.environ.get("MD_MAX_KEPT_JOBS", "50"))
JOB_FILE = "job.json"
INPUT_STRUCTURE = "input.pdb"
INPUT_STATE = "input_state.xml"

QUEUED, RUNNING, COMPLETED, FAILED, CANCELLED = "queued", "running", "completed", "failed", "cancelled"
TERMINAL = (COMPLETED, FAILED, CANCELLED)


@dataclass
class Job:
    id: str
    job_type: str
    structure_pdb: str
    params: MDParameters
    seed: int
    workdir: Path
    status: str = QUEUED
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    progress: dict[str, Any] = field(default_factory=dict)
    warnings: list[dict[str, str]] = field(default_factory=list)
    error: Optional[str] = None
    result: dict[str, Any] = field(default_factory=dict)
    cancel_requested: bool = False
    max_trajectory_bytes: Optional[int] = None
    # MDsm only
    state_xml: Optional[str] = None
    allow_cpu_long_run: bool = False
    resume_from: dict[str, Any] = field(default_factory=dict)   # where the backend asked it to start
    ligands: list[dict[str, Any]] = field(default_factory=list)  # MDeq: ligand specs; MDsm: [{"sdf": charged}]
    checkpoint: dict[str, Any] = field(default_factory=dict)    # the latest local restart point
    chunks: list[dict[str, Any]] = field(default_factory=list)  # finished chunks
    resumed: int = 0

    def to_dict(self) -> dict[str, Any]:
        progress = dict(self.progress)
        if self.job_type == "MDsm":
            progress["chunks"] = [dict(c) for c in self.chunks]
        engine = self.result.get("engine") or progress.get("engine")
        return {
            "id": self.id,
            "job_type": self.job_type,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "progress": progress,
            "warnings": list(self.warnings),
            "error": self.error,
            "result": dict(self.result),
            "seed": self.seed,
            "resolved_parameters": self.params.model_dump(mode="json"),
            "openmm_version": openmm.__version__,
            "engine": engine,
            "cupotential_version": engines.version() if engine == engines.CUPOTENTIAL else None,
            "resumed": self.resumed,
        }

    def output_path(self, name: str) -> Optional[Path]:
        """The file behind an output name, or None for a name this job type does not have."""
        filename = output_file(name) if self.job_type == "MDsm" else OUTPUT_FILES.get(name)
        return self.workdir / filename if filename else None

    def output_ready(self, name: str) -> bool:
        """Finished outputs: everything once the job completed; a chunk as soon as it is finished."""
        if self.status == COMPLETED:
            return True
        if self.job_type != "MDsm" or not self.chunks:
            return False
        return name == "topology" or any(name in chunk_files(c["index"]) for c in self.chunks)

    def save(self) -> None:
        record = {
            "id": self.id, "job_type": self.job_type, "seed": self.seed, "status": self.status,
            "created_at": self.created_at, "started_at": self.started_at, "finished_at": self.finished_at,
            "progress": self.progress, "warnings": self.warnings, "error": self.error, "result": self.result,
            "params": self.params.model_dump(mode="json"), "max_trajectory_bytes": self.max_trajectory_bytes,
            "allow_cpu_long_run": self.allow_cpu_long_run, "resume_from": self.resume_from,
            "checkpoint": self.checkpoint, "chunks": self.chunks, "resumed": self.resumed,
            "ligands": self.ligands,
        }
        temporary = self.workdir / (JOB_FILE + ".tmp")
        temporary.write_text(json.dumps(record))
        os.replace(temporary, self.workdir / JOB_FILE)

    @classmethod
    def load(cls, workdir: Path) -> "Job":
        record = json.loads((workdir / JOB_FILE).read_text())
        state_path = workdir / INPUT_STATE
        return cls(
            id=record["id"], job_type=record["job_type"],
            structure_pdb=(workdir / INPUT_STRUCTURE).read_text(),
            params=MDParameters.model_validate(record["params"]), seed=record["seed"], workdir=workdir,
            status=record["status"], created_at=record["created_at"], started_at=record["started_at"],
            finished_at=record["finished_at"], progress=record["progress"], warnings=record["warnings"],
            error=record["error"], result=record["result"], max_trajectory_bytes=record["max_trajectory_bytes"],
            state_xml=state_path.read_text() if state_path.exists() else None,
            allow_cpu_long_run=record["allow_cpu_long_run"], resume_from=record["resume_from"],
            checkpoint=record["checkpoint"], chunks=record["chunks"], resumed=record["resumed"],
            ligands=record.get("ligands") or [],
        )


class JobQueue:
    def __init__(self, work_dir: Path = WORK_DIR, start: bool = True):
        self._work_dir = work_dir
        self._work_dir.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._pending: "queue.Queue[str]" = queue.Queue()
        self._lock = threading.Lock()
        self._rescan()
        self._worker = threading.Thread(target=self._run_forever, name="md-worker", daemon=True)
        if start:
            self._worker.start()

    def start(self) -> None:
        if not self._worker.is_alive():
            self._worker.start()

    def _rescan(self) -> None:
        """Pick up the jobs a previous process of this container left behind."""
        found = []
        for workdir in self._work_dir.iterdir():
            if not (workdir / JOB_FILE).exists():
                continue
            try:
                found.append(Job.load(workdir))
            except Exception as exc:  # a half-written directory: nothing to resume from
                logger.warning("Ignoring unreadable job in %s: %s", workdir, exc)
        for job in sorted(found, key=lambda j: j.created_at):
            if job.status not in TERMINAL:
                if job.job_type == "MDeq":
                    job.progress, job.result = {}, {}
                job.status = QUEUED
                job.resumed += 1
                if job.job_type == "MDsm" and job.checkpoint:
                    ns = job.checkpoint.get("step", 0) * job.params.production.timestep_fs / 1e6
                    where = f"from its checkpoint at {ns:g} ns"
                else:
                    where = "from the start"
                job.warnings.append({
                    "code": "resumed",
                    "message": f"The MD service restarted; the job continued {where} (resume {job.resumed}).",
                })
                job.save()
                self._pending.put(job.id)
            self._jobs[job.id] = job
            self._order.append(job.id)
        if found:
            logger.info("Recovered %d job(s), %d to run", len(found), self._pending.qsize())

    def submit(self, job_type: str, structure_pdb: str, params: MDParameters, seed: Optional[int],
               max_trajectory_bytes: Optional[int] = None, state_xml: Optional[str] = None,
               allow_cpu_long_run: bool = False, resume_from: Optional[dict[str, Any]] = None,
               ligands: Optional[list[dict[str, Any]]] = None) -> Job:
        job_id = uuid.uuid4().hex
        workdir = self._work_dir / job_id
        workdir.mkdir(parents=True, exist_ok=True)
        (workdir / INPUT_STRUCTURE).write_text(structure_pdb)
        if state_xml is not None:
            (workdir / INPUT_STATE).write_text(state_xml)
        job = Job(
            id=job_id,
            job_type=job_type,
            structure_pdb=structure_pdb,
            params=params,
            seed=seed if seed is not None else secrets.randbelow(2**31 - 1) + 1,
            workdir=workdir,
            max_trajectory_bytes=max_trajectory_bytes,
            state_xml=state_xml,
            allow_cpu_long_run=allow_cpu_long_run,
            resume_from=dict(resume_from or {}),
            ligands=list(ligands or []),
        )
        job.save()
        with self._lock:
            self._jobs[job_id] = job
            self._order.append(job_id)
            self._prune()
        self._pending.put(job_id)
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def snapshot(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def cancel(self, job_id: str) -> Optional[str]:
        """Cancel a job: at once if queued, at the next progress check if running.

        Returns the job's status afterwards, or None for an unknown job.
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status == QUEUED:
                job.status = CANCELLED
                job.error = "Cancelled before it started."
                job.finished_at = time.time()
                job.save()
            elif job.status == RUNNING:
                job.cancel_requested = True
            return job.status

    def cancel_all(self) -> int:
        """Cancel every unfinished job (the backend's reset: no session can collect them)."""
        with self._lock:
            unfinished = [j for j in self._jobs.values() if j.status not in TERMINAL]
        for job in unfinished:
            self.cancel(job.id)
        return len(unfinished)

    def delete(self, job_id: str) -> Optional[bool]:
        """Forget a finished job and its files. None if unknown, False if it is still running."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status not in TERMINAL:
                return False
            del self._jobs[job_id]
            self._order.remove(job_id)
        shutil.rmtree(job.workdir, ignore_errors=True)
        return True

    def queue_position(self, job_id: str) -> int:
        with self._lock:
            waiting = [j for j in self._order if self._jobs[j].status == QUEUED]
        return waiting.index(job_id) if job_id in waiting else -1

    def _prune(self) -> None:
        """Forget the oldest finished jobs beyond MAX_KEPT_JOBS (caller holds the lock)."""
        finished = [j for j in self._order if self._jobs[j].status in TERMINAL]
        for job_id in finished[: max(0, len(self._order) - MAX_KEPT_JOBS)]:
            shutil.rmtree(self._jobs[job_id].workdir, ignore_errors=True)
            del self._jobs[job_id]
            self._order.remove(job_id)

    def _run_forever(self) -> None:
        while True:
            job_id = self._pending.get()
            job = self.get(job_id)
            if job is not None:
                self._run(job)

    def _resume_point(self, job: Job) -> ResumePoint:
        """Where an MDsm starts: its own latest local checkpoint, else where the backend asked."""
        earlier = dict(job.resume_from.get("earlier_chunks") or {})
        if job.checkpoint and (job.workdir / LOCAL_STATE).exists():
            chunk = job.checkpoint["chunk"]
            # The checkpoint closing a chunk comes before the chunk is recorded as
            # finished; if both happened, continue with the next chunk.
            if any(c["index"] == chunk for c in job.chunks):
                chunk += 1
            return ResumePoint(chunk=chunk, step=job.checkpoint["step"],
                               state_xml=(job.workdir / LOCAL_STATE).read_text(),
                               checkpoint=job.workdir / LOCAL_CHECKPOINT, earlier_chunks=earlier)
        return ResumePoint(chunk=int(job.resume_from.get("start_chunk") or 0),
                           step=int(job.resume_from.get("start_step") or 0), earlier_chunks=earlier)

    def _run(self, job: Job) -> None:
        trace = RunTrace(job.id, job.job_type, **{
            "md.seed": job.seed,
            "md.resumed_from_chunk": int(job.resume_from.get("start_chunk") or 0) if job.resume_from else None,
        })

        def update(progress: dict[str, Any]) -> None:
            with self._lock:
                job.progress = progress
            trace.progress(progress)

        def warn(warning: dict[str, str]) -> None:
            with self._lock:
                job.warnings.append(warning)

        def on_checkpoint(point: dict[str, Any]) -> None:
            with self._lock:
                job.checkpoint = dict(point)
                job.save()

        def on_chunk(chunk: dict[str, Any]) -> None:
            with self._lock:
                job.chunks.append(dict(chunk))
                job.save()
            trace.chunk(chunk)

        with self._lock:
            if job.status == CANCELLED:
                trace.finish(CANCELLED)
                return
            job.status = RUNNING
            job.started_at = job.started_at or time.time()
            job.save()
        try:
            if job.job_type == "MDsm":
                result = run_mdsm(
                    job.structure_pdb, job.state_xml or "", job.params, job.seed, job.workdir, update, warn,
                    should_stop=lambda: job.cancel_requested, max_trajectory_bytes=job.max_trajectory_bytes,
                    allow_cpu_long_run=job.allow_cpu_long_run, resume=self._resume_point(job),
                    on_checkpoint=on_checkpoint, on_chunk=on_chunk,
                    ligands_sdf=job.ligands[0]["sdf"] if job.ligands else None,
                )
            else:
                run = run_mdeq(job.structure_pdb, job.params, job.seed, job.workdir, update, warn,
                               should_stop=lambda: job.cancel_requested,
                               max_trajectory_bytes=job.max_trajectory_bytes, ligand_specs=job.ligands or None)
                result = {
                    "atoms": run.atoms,
                    "frames": run.frames,
                    "platform": run.platform,
                    "device": run.device,
                    "engine": run.engine,
                    "trajectory_atoms": run.trajectory_atoms,
                    "forcefield": run.forcefield,
                    "preparation": run.preparation,
                    "convergence": run.convergence,
                    "trajectory_format": "dcd",
                }
        except JobCancelled:
            self._finish(job, CANCELLED, error="Cancelled while running.")
            trace.finish(CANCELLED, progress=job.progress)
            return
        except CpuLongRunRefused as exc:
            job.warnings.append({"code": "cpu_long_run", "message": str(exc)})
            self._finish(job, FAILED, error=str(exc))
            trace.finish(FAILED, str(exc), job.progress)
            return
        except Exception as exc:
            logger.warning("Job %s failed: %s\n%s", job.id, exc, traceback.format_exc())
            self._finish(job, FAILED, error=str(exc) or exc.__class__.__name__)
            trace.finish(FAILED, str(exc) or exc.__class__.__name__, job.progress)
            return
        with self._lock:
            job.result = result
        self._finish(job, COMPLETED)
        trace.finish(COMPLETED, progress=job.progress, result=result)

    def _finish(self, job: Job, status: str, error: Optional[str] = None) -> None:
        with self._lock:
            job.status = status
            job.error = error
            job.finished_at = time.time()
            job.save()


def jobs_in(work_dir: Path) -> list[str]:
    """Ids of the jobs recorded under ``work_dir`` (tests and diagnostics)."""
    return sorted(p.name for p in work_dir.iterdir() if (p / JOB_FILE).exists())
