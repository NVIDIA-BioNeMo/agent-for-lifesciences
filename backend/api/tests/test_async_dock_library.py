# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for step-based BackgroundTool execution and async DockLib (Tier 1.8b)."""

from __future__ import annotations

import asyncio
import csv
import io
import math
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from unittest.mock import AsyncMock, patch

import pytest

from api.conversations.candidates import capture_from_result
from api.db.models import JobStatus
from api.graph.state import job_notice
from api.jobs import manager as job_manager_mod
from api.jobs.formatting import describe_job
from api.jobs.manager import JobManager, cancel_background_job
from api.jobs.reconciler import JobReconciler
from api.state.format import format_job_notices
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import DataStorageService
from api.tools.base import (
    BackgroundTool,
    ContentType,
    DataIOCategory,
    INVALID_ARGUMENTS,
    JobPoll,
    JobStep,
    SubmittedJob,
    _session_id_ctx,
    _storage_ctx,
)
from api.tools.dock_library import (
    CHUNK_PROGRESS_MAX_FRACTION,
    CHUNK_SIZE,
    POSEBUSTERS_BATCH_SIZE,
    POSEBUSTERS_MAX_COMPOUNDS,
    PREVIEW_SAMPLES_PER_CHUNK,
    STEP_CONCURRENCY,
    DockLibraryTool,
    _validate_poses_batched,
    sample_chunk_poses,
    split_sdf_records,
    stamp_sdf_title,
)
from api.tools.md import JobCancelTool, JobStatusTool
from api.tools.packs import PACKS_BY_ID, infer_tools_from_state
from api.tools.registry import ToolRegistry, _register_default_tools

SESSION = "sess-docklib-test"

SAMPLE_SDF = (
    "lig\n     RDKit          3D\n\n"
    "  2  1  0  0  0  0  0  0  0  0999 V2000\n"
    "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
    "    1.5000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
    "  1  2  1  0\n"
    "M  END\n"
)


def _receptor_pdb(center=(10.0, 0.0, 0.0), count=30) -> str:
    cx, cy, cz = center
    lines = []
    for i in range(count):
        x = cx + (i % 5) * 0.8
        y = cy + ((i // 5) % 3) * 0.8
        z = cz + (i // 15) * 0.8
        lines.append(
            f"ATOM  {i + 1:5d}  CA  ALA A{i + 1:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C"
        )
    lines.append("END")
    return "\n".join(lines) + "\n"


def _del_csv(n: int, *, include_names: bool = True, dup_counts: bool = False) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    if include_names:
        writer.writerow(["SMILES", "compound_id", "count_PGK2"])
        for i in range(n):
            count_val = str(i % 3) if dup_counts else str(n - i)
            writer.writerow([f"C{'C' * (i % 6)}O", f"del_{i + 1:04d}", count_val])
    else:
        writer.writerow(["SMILES", "count_PGK2"])
        for i in range(n):
            writer.writerow([f"C{'C' * (i % 6)}O", str(i % 3 if dup_counts else n - i)])
    return buf.getvalue().encode("utf-8")


class InMemoryJobStore:
    """Minimal in-memory JobStore matching JobReconciler and JobManager contracts."""

    def __init__(self) -> None:
        self.jobs: dict[str, dict[str, Any]] = {}
        self.leases: dict[str, tuple[str, datetime]] = {}
        self._seq = 0

    async def create(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        session_id: Optional[str],
        request_id: Optional[str],
        job_type: str,
        upstream_job_id: Optional[str],
        progress: dict[str, Any],
        idempotency_key: Optional[str],
        depends_on_job_id: Optional[str] = None,
    ) -> dict[str, Any]:
        self._seq += 1
        jid = f"job-{self._seq:04d}"
        status = JobStatus.PENDING.value if depends_on_job_id else JobStatus.QUEUED_UPSTREAM.value
        row = {
            "id": jid,
            "tool_name": tool_name,
            "job_type": job_type,
            "status": status,
            "arguments": arguments,
            "session_id": session_id,
            "request_id": request_id,
            "upstream_job_id": upstream_job_id,
            "depends_on_job_id": depends_on_job_id,
            "progress": dict(progress),
            "result": None,
            "error": None,
            "idempotency_key": idempotency_key,
            "notified_at": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self.jobs[jid] = row
        return dict(row)

    async def get(self, job_id: str) -> Optional[dict[str, Any]]:
        row = self.jobs.get(job_id)
        return dict(row) if row is not None else None

    async def find_active(self, session_id: str, idempotency_key: str) -> Optional[dict[str, Any]]:
        active = {JobStatus.PENDING.value, JobStatus.QUEUED_UPSTREAM.value, JobStatus.RUNNING.value}
        for row in self.jobs.values():
            if (
                row["session_id"] == session_id
                and row["idempotency_key"] == idempotency_key
                and row["status"] in active
            ):
                return dict(row)
        return None

    async def count_active(self, session_id: str) -> int:
        active = {JobStatus.PENDING.value, JobStatus.QUEUED_UPSTREAM.value, JobStatus.RUNNING.value}
        return sum(
            1 for r in self.jobs.values() if r["session_id"] == session_id and r["status"] in active
        )

    async def list_active(self) -> list[dict[str, Any]]:
        active = {JobStatus.PENDING.value, JobStatus.QUEUED_UPSTREAM.value, JobStatus.RUNNING.value}
        return [dict(r) for r in self.jobs.values() if r["status"] in active]

    async def claim(self, job_id: str, owner: str, lease_seconds: float) -> bool:
        now = datetime.now(timezone.utc)
        existing = self.leases.get(job_id)
        if existing is not None:
            holder, expires = existing
            if holder != owner and expires > now:
                return False
        self.leases[job_id] = (owner, now + timedelta(seconds=lease_seconds))
        return True

    async def release(self, owner: str) -> None:
        for jid in [k for k, (h, _) in self.leases.items() if h == owner]:
            self.leases.pop(jid, None)

    async def update(self, job_id: str, **fields: Any) -> None:
        row = self.jobs[job_id]
        for k, v in fields.items():
            if k == "status" and isinstance(v, JobStatus):
                row[k] = v.value
            else:
                row[k] = v


def _make_storage() -> SessionScopedStorage:
    repo = InMemoryDataArtifactRepository()
    return SessionScopedStorage(DataStorageService(repository=repo), SESSION)


@asynccontextmanager
async def _storage_scope_for(storage: SessionScopedStorage):
    yield storage


# ---------------------------------------------------------------------------
# 1. Generic step-based BackgroundTool + JobReconciler behavior
# ---------------------------------------------------------------------------


class _FakeStepTool(BackgroundTool):
    def __init__(self, total_steps: int = 3, *, step_delay: float = 0.0) -> None:
        super().__init__()
        self._total = total_steps
        self._delay = step_delay
        self.steps_run: list[int] = []
        self.collected = False
        self.on_step_started: Optional[asyncio.Event] = None
        self.release_step: Optional[asyncio.Event] = None

    @property
    def name(self) -> str:
        return "fake_step_tool"

    @property
    def job_type(self) -> str:
        return "StepTest"

    @property
    def step_based(self) -> bool:
        return True

    @property
    def service_url(self) -> str:
        return "http://fake:8000"

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.BOTH

    def get_schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "parameters": {"type": "object"}}}

    async def submit(self, arguments: dict[str, Any]) -> SubmittedJob:
        return SubmittedJob(
            upstream_id="manifest-1",
            progress={"phase": "queued", "fraction": 0.0},
            result={"completed": []},
        )

    async def step(self, job: dict[str, Any], storage: Any) -> JobStep:
        completed = list((job.get("result") or {}).get("completed") or [])
        next_idx = len(completed)
        if self.on_step_started is not None:
            self.on_step_started.set()
        if self.release_step is not None:
            await self.release_step.wait()
        if self._delay:
            await asyncio.sleep(self._delay)
        self.steps_run.append(next_idx)
        completed.append(next_idx)
        done = len(completed) >= self._total
        return JobStep(
            done=done,
            progress={
                "phase": f"step {len(completed)}/{self._total}",
                "fraction": len(completed) / self._total,
            },
            checkpoint={"completed": completed},
        )

    async def collect(self, job: dict[str, Any], storage: Any, poll: JobPoll) -> dict[str, Any]:
        self.collected = True
        completed = list((job.get("result") or {}).get("completed") or [])
        return {"steps_completed": completed, "artifact_refs": []}


class _FakePollTool(BackgroundTool):
    def __init__(self) -> None:
        super().__init__()
        self.poll_count = 0

    @property
    def name(self) -> str:
        return "fake_poll_tool"

    @property
    def job_type(self) -> str:
        return "MDeq"

    @property
    def service_url(self) -> str:
        return "http://fake-md:8000"

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.BOTH

    def get_schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "parameters": {"type": "object"}}}

    async def submit(self, arguments: dict[str, Any]) -> SubmittedJob:
        return SubmittedJob(upstream_id="md-up-1", progress={"fraction": 0.0})

    async def poll(self, upstream_id: str) -> JobPoll:
        self.poll_count += 1
        return JobPoll(status="running", progress={"fraction": 0.5})

    async def collect(self, job: dict[str, Any], storage: Any, poll: JobPoll) -> dict[str, Any]:
        return {}


@pytest.mark.asyncio
async def test_reconciler_step_job_does_not_block_poll_tick():
    """A slow step-based job runs in its own task so MD polling never stalls."""
    store = InMemoryJobStore()
    storage = _make_storage()
    step_tool = _FakeStepTool(total_steps=1)
    step_tool.on_step_started = asyncio.Event()
    step_tool.release_step = asyncio.Event()
    poll_tool = _FakePollTool()

    reg = ToolRegistry()
    reg.register(step_tool)
    reg.register(poll_tool)

    manager = JobManager(session=None, background_store=store)
    _, step_jid, _ = await manager.submit_background(step_tool, {}, session_id=SESSION)
    _, poll_jid, _ = await manager.submit_background(poll_tool, {}, session_id=SESSION)

    reconciler = JobReconciler(
        reg, store=store, storage_scope=lambda _sid: _storage_scope_for(storage)
    )

    # First tick spawns the step job without waiting for release_step, AND polls poll_tool.
    await reconciler.tick()
    assert poll_tool.poll_count == 1

    # Second tick polls poll_tool again while step_tool is still blocked!
    await asyncio.wait_for(step_tool.on_step_started.wait(), timeout=2.0)
    await reconciler.tick()
    assert poll_tool.poll_count == 2
    assert step_tool.steps_run == []

    # Release the step job and wait for completion.
    step_tool.release_step.set()
    await reconciler.wait_for_steps()

    final = await store.get(step_jid)
    assert final["status"] == JobStatus.COMPLETED.value
    assert final["result"]["steps_completed"] == [0]
    assert step_tool.collected is True
    assert (await store.get(poll_jid))["status"] == JobStatus.RUNNING.value


@pytest.mark.asyncio
async def test_reconciler_step_job_resumes_from_checkpoint_on_second_replica():
    """Stopping replica A after step 0 lets replica B resume from step 1 without redoing step 0."""
    store = InMemoryJobStore()
    storage = _make_storage()

    step_tool = _FakeStepTool(total_steps=3)
    reg = ToolRegistry()
    reg.register(step_tool)

    manager = JobManager(session=None, background_store=store)
    _, jid, _ = await manager.submit_background(step_tool, {}, session_id=SESSION)

    # Simulate replica A completing step 0 and then dying (releasing lease).
    replica_a = JobReconciler(
        reg, store=store, storage_scope=lambda _sid: _storage_scope_for(storage)
    )
    orig_step = step_tool.step
    step_zero_done = asyncio.Event()
    block_step_one = asyncio.Event()

    async def gated_step(job, st):
        done_so_far = len((job.get("result") or {}).get("completed") or [])
        if done_so_far == 1:
            step_zero_done.set()
            await block_step_one.wait()
        return await orig_step(job, st)

    step_tool.step = gated_step  # type: ignore[method-assign]
    await replica_a.tick()
    await asyncio.wait_for(step_zero_done.wait(), timeout=2.0)

    # Stop replica A mid-job (cancels step task and releases lease).
    await replica_a.stop()
    mid = await store.get(jid)
    assert mid["status"] == JobStatus.RUNNING.value
    assert mid["result"]["completed"] == [0]
    assert step_tool.steps_run == [0]

    # Replica B starts up on the same store with normal step() and finishes steps 1 & 2.
    step_tool.step = orig_step  # type: ignore[method-assign]
    replica_b = JobReconciler(
        reg, store=store, storage_scope=lambda _sid: _storage_scope_for(storage)
    )
    await replica_b.tick()
    await replica_b.wait_for_steps()

    final = await store.get(jid)
    assert final["status"] == JobStatus.COMPLETED.value
    assert final["result"]["steps_completed"] == [0, 1, 2]
    # Step 0 was NOT re-executed by replica B!
    assert step_tool.steps_run == [0, 1, 2]


@pytest.mark.asyncio
async def test_reconciler_cancel_mid_step_never_clobbers_cancelled():
    """Cancelling a step-based job while step 0 is in flight prevents step 1 and preserves CANCELLED."""
    store = InMemoryJobStore()
    storage = _make_storage()
    step_tool = _FakeStepTool(total_steps=3)
    step_tool.on_step_started = asyncio.Event()
    step_tool.release_step = asyncio.Event()

    reg = ToolRegistry()
    reg.register(step_tool)
    manager = JobManager(session=None, background_store=store)
    _, jid, _ = await manager.submit_background(step_tool, {}, session_id=SESSION)

    reconciler = JobReconciler(
        reg, store=store, storage_scope=lambda _sid: _storage_scope_for(storage)
    )
    await reconciler.tick()
    await asyncio.wait_for(step_tool.on_step_started.wait(), timeout=2.0)

    # Cancel while step 0 is still executing.
    job_row = await store.get(jid)
    await cancel_background_job(job_row, store, reg)
    assert (await store.get(jid))["status"] == JobStatus.CANCELLED.value

    # Release step 0 -> reconciler sees CANCELLED and exits without running step 1 or collect().
    step_tool.release_step.set()
    await reconciler.wait_for_steps()

    final = await store.get(jid)
    assert final["status"] == JobStatus.CANCELLED.value
    assert step_tool.steps_run == [0]
    assert step_tool.collected is False


def test_max_active_jobs_per_session_default_is_four(monkeypatch):
    monkeypatch.delenv("AEVOM_MAX_ACTIVE_JOBS_PER_SESSION", raising=False)
    assert job_manager_mod.MAX_ACTIVE_JOBS_PER_SESSION == 4


# ---------------------------------------------------------------------------
# 2. DockLibraryTool as async DockLib BackgroundTool (including 1,388-compound E2E)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dock_library_submit_rejects_duplicate_names_and_empty_box_upfront():
    """Fast <100 ms validation refuses duplicate names_column and off-receptor boxes before creating a job."""
    storage = _make_storage()
    receptor = await storage.store("pdb", _receptor_pdb().encode())
    dup_csv = await storage.store("csv", _del_csv(10, include_names=False, dup_counts=True))

    tool = DockLibraryTool()
    tool._call_service = AsyncMock(side_effect=AssertionError("Vina must not be called"))
    tool._embed = AsyncMock(side_effect=AssertionError("RDKit must not be called"))

    store = InMemoryJobStore()
    reg = ToolRegistry()
    reg.register(tool)
    manager = JobManager(session=None, background_store=store)

    # 1. Duplicate names_column='count_PGK2'
    res_dup = await reg.execute(
        "dock_library",
        {
            "receptor_pdb_ref": receptor,
            "library_ref": dup_csv,
            "names_column": "count_PGK2",
            "center_x": 10.0,
            "center_y": 0.0,
            "center_z": 0.0,
        },
        storage=storage,
        session_id=SESSION,
        job_manager=manager,
    )
    assert res_dup.content_type == ContentType.ERROR
    assert res_dup.metadata.get(INVALID_ARGUMENTS) is True
    assert "Duplicate compound names" in res_dup.data
    assert "count_PGK2" in res_dup.data
    assert store.jobs == {}

    # 2. Empty receptor box (center far away from receptor atoms)
    good_csv = await storage.store("csv", _del_csv(10, include_names=True))
    res_box = await reg.execute(
        "dock_library",
        {
            "receptor_pdb_ref": receptor,
            "library_ref": good_csv,
            "center_x": 200.0,
            "center_y": 200.0,
            "center_z": 200.0,
        },
        storage=storage,
        session_id=SESSION,
        job_manager=manager,
    )
    assert res_box.content_type == ContentType.ERROR
    assert res_box.metadata.get(INVALID_ARGUMENTS) is True
    assert "0 receptor" in res_box.data or "no receptor" in res_box.data.lower() or "atom" in res_box.data.lower()
    assert store.jobs == {}


@pytest.mark.asyncio
async def test_1388_compound_library_end_to_end_docklib_background_job():
    """Full 1,388-compound DEL library runs as chunked DockLib over 22 chunks (2 concurrent),
    sends SMILES directly to /dock-library, batches PoseBusters <= 200, cleans up shards,
    formats job_status + job_notice, and feeds candidate ledger capture."""
    n_compounds = 1388
    expected_chunks = math.ceil(n_compounds / CHUNK_SIZE)  # 22

    storage = _make_storage()
    receptor = await storage.store("pdb", _receptor_pdb().encode())
    lib_ref = await storage.store("csv", _del_csv(n_compounds, include_names=True))

    tool = DockLibraryTool()
    tool._embed = AsyncMock(side_effect=AssertionError("Async DockLib must not call RDKit embed"))

    call_log: list[dict[str, Any]] = []
    in_flight = 0
    max_in_flight = 0

    async def fake_vina(endpoint: str, method: str, json_data: dict, timeout: float):
        nonlocal in_flight, max_in_flight
        assert endpoint == "/dock-library"
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            # Yield briefly so concurrent asyncio.gather chunks actually overlap.
            await asyncio.sleep(0.002)
            ligands = json_data["ligands"]
            assert len(ligands) <= CHUNK_SIZE
            # SMILES sent directly to Vina rather than pre-embedded SDFs.
            assert all("smiles" in lig and "sdf" not in lig for lig in ligands)
            call_log.append({"count": len(ligands), "first": ligands[0]["name"]})

            rows = []
            for lig in ligands:
                idx = int(lig["name"].split("_")[1])
                aff = round(-11.0 + (idx % 50) * 0.1, 2)
                rows.append({
                    "name": lig["name"],
                    "best_affinity": aff,
                    "rotatable_bonds": 3,
                    "poses": [{"rank": 1, "affinity": aff, "sdf": SAMPLE_SDF, "pdbqt": "ATOM 1\n"}],
                })
            return {
                "success": True,
                "engine": "unidock",
                "gpu_accelerated": True,
                "execution_time_ms": 120,
                "results": rows,
                "errors": [],
            }
        finally:
            in_flight -= 1

    tool._call_service = fake_vina  # type: ignore[method-assign]

    pb_batch_sizes: list[int] = []
    pb_energy_flags: list[bool] = []

    async def fake_posebusters(
        receptor_pdb: str,
        ligands: list[dict[str, Any]],
        *,
        timeout: float = 45.0,
        include_energy_ratio: bool = True,
    ):
        assert len(ligands) <= POSEBUSTERS_BATCH_SIZE
        assert "ATOM" in receptor_pdb
        pb_batch_sizes.append(len(ligands))
        pb_energy_flags.append(include_energy_ratio)
        vrows = [
            {
                "name": lig["name"],
                "passes_all": (i % 10 != 0),
                "failed_checks": [] if (i % 10 != 0) else ["minimum_distance_to_protein"],
                "min_protein_ligand_distance_a": 2.9 if (i % 10 != 0) else 1.4,
            }
            for i, lig in enumerate(ligands)
        ]
        passed = sum(1 for r in vrows if r["passes_all"])
        return {
            "total": len(vrows),
            "passed": passed,
            "failed": len(vrows) - passed,
            "results": vrows,
        }

    store = InMemoryJobStore()
    reg = ToolRegistry()
    reg.register(tool)
    status_tool = JobStatusTool()
    status_tool.store = store
    cancel_tool = JobCancelTool()
    cancel_tool.store = store
    cancel_tool.registry = reg
    reg.register(status_tool)
    reg.register(cancel_tool)

    manager = JobManager(session=None, background_store=store)

    # 1. Submit returns immediately with job_id and zero Vina calls yet.
    submit_res = await reg.execute(
        "dock_library",
        {
            "receptor_pdb_ref": receptor,
            "library_ref": lib_ref,
            "center_x": 10.0,
            "center_y": 0.0,
            "center_z": 0.0,
            "exhaustiveness": 16,
        },
        storage=storage,
        session_id=SESSION,
        job_manager=manager,
    )
    assert submit_res.content_type == ContentType.TEXT
    job_id = submit_res.job_id
    assert job_id is not None
    assert "DockLib" in submit_res.data
    assert "1388 compound(s)" in submit_res.data
    assert f"{expected_chunks} chunk(s)" in submit_res.data
    assert call_log == []

    # Running status formatting before completion
    queued_job = await store.get(job_id)
    assert queued_job["job_type"] == "DockLib"
    assert "DockLib" in describe_job(queued_job)
    assert "0 of 1388" in describe_job(queued_job)

    # 2. Drive JobReconciler to completion with patched PoseBusters validator.
    reconciler = JobReconciler(
        reg, store=store, storage_scope=lambda _sid: _storage_scope_for(storage)
    )
    with patch("api.tools.pose_validation.validate_docked_poses", side_effect=fake_posebusters):
        await reconciler.tick()
        await reconciler.wait_for_steps()

    final = await store.get(job_id)
    assert final["status"] == JobStatus.COMPLETED.value
    assert len(call_log) == expected_chunks
    assert max_in_flight == STEP_CONCURRENCY

    # PoseBusters ran in fast-mode batches <= 50 bounded to top POSEBUSTERS_MAX_COMPOUNDS (200).
    assert sum(pb_batch_sizes) == POSEBUSTERS_MAX_COMPOUNDS
    assert all(sz <= POSEBUSTERS_BATCH_SIZE for sz in pb_batch_sizes)
    assert pb_energy_flags and all(flag is False for flag in pb_energy_flags)

    res = final["result"]
    assert res["docked"] == n_compounds
    assert res["requested"] == n_compounds
    assert res["failed"] == 0
    assert res["poses_ref"].startswith("sdf_")
    assert res["scores_ref"].startswith("csv_")
    assert res["pdbqt_ref"].startswith("json_")
    assert res["pose_validation"]["total"] == POSEBUSTERS_MAX_COMPOUNDS
    assert res["pose_validation"]["total_docked"] == n_compounds
    assert res["pose_validation"]["mode"] == "fast"
    assert res["pose_validation"]["scope"] == f"top_{POSEBUSTERS_MAX_COMPOUNDS}"
    assert final["progress"]["phase"] == "completed"
    assert final["progress"]["fraction"] == 1.0

    # Verify stored poses and scores CSV hold all 1,388 entries + PoseBusters columns.
    poses_text = (await storage.retrieve(res["poses_ref"])).decode("utf-8")
    assert len(split_sdf_records(poses_text)) == n_compounds

    scores_text = (await storage.retrieve(res["scores_ref"])).decode("utf-8")
    score_rows = list(csv.DictReader(io.StringIO(scores_text)))
    assert len(score_rows) == n_compounds
    assert "posebusters_passed" in score_rows[0]

    # Verify temporary shards and manifest were cleaned up from session storage!
    all_artifacts = await storage.list_artifacts()
    ephemeral_left = [
        a for a in all_artifacts if (a.get("metadata") or {}).get("ephemeral")
    ]
    assert ephemeral_left == []

    # 3. Verify job_status tool formatting, candidate capture, and [JOBS FINISHED] notice.
    status_res = await reg.execute(
        "job_status",
        {"job_id": job_id},
        storage=storage,
        session_id=SESSION,
    )
    assert status_res.content_type == ContentType.TEXT
    assert res["poses_ref"] in status_res.data
    assert res["scores_ref"] in status_res.data
    assert "PoseBusters" in status_res.data
    assert f"top {POSEBUSTERS_MAX_COMPOUNDS} of {n_compounds}" in status_res.data
    assert "aevom.load_df(" in status_res.data

    captured = capture_from_result("job_status", status_res)
    assert len(captured) == 50  # top 50 hits captured into candidate ledger
    assert all("affinity_kcal_mol" in row["scores"] for row in captured)

    notice = job_notice(final)
    assert notice["poses_ref"] == res["poses_ref"]
    assert notice["scores_ref"] == res["scores_ref"]
    formatted = format_job_notices([notice])
    assert f"DockLib {job_id} completed (poses {res['poses_ref']}, scores {res['scores_ref']})" in formatted


@pytest.mark.asyncio
async def test_docklib_with_pre_embedded_ligand_sdf_refs():
    """Async DockLib also handles pre-embedded ligand_sdf_refs cleanly."""
    storage = _make_storage()
    receptor = await storage.store("pdb", _receptor_pdb().encode())
    lig1 = await storage.store("sdf", SAMPLE_SDF.encode())
    lig2 = await storage.store("sdf", SAMPLE_SDF.encode())

    tool = DockLibraryTool()
    seen_payloads: list[dict[str, Any]] = []

    async def fake_vina(endpoint: str, method: str, json_data: dict, timeout: float):
        seen_payloads.append(json_data)
        return {
            "success": True,
            "engine": "vina",
            "gpu_accelerated": False,
            "execution_time_ms": 50,
            "results": [
                {
                    "name": lig["name"],
                    "best_affinity": -7.8,
                    "poses": [{"rank": 1, "affinity": -7.8, "sdf": SAMPLE_SDF, "pdbqt": "ATOM\n"}],
                }
                for lig in json_data["ligands"]
            ],
            "errors": [],
        }

    tool._call_service = fake_vina  # type: ignore[method-assign]
    store = InMemoryJobStore()
    reg = ToolRegistry()
    reg.register(tool)
    manager = JobManager(session=None, background_store=store)

    submit_res = await reg.execute(
        "dock_library",
        {
            "receptor_pdb_ref": receptor,
            "ligand_sdf_refs": [lig1, lig2],
            "names": ["hit_a", "hit_b"],
            "center_x": 10.0,
            "center_y": 0.0,
            "center_z": 0.0,
        },
        storage=storage,
        session_id=SESSION,
        job_manager=manager,
    )
    assert submit_res.job_id is not None

    reconciler = JobReconciler(
        reg, store=store, storage_scope=lambda _sid: _storage_scope_for(storage)
    )
    with patch("api.tools.pose_validation.validate_docked_poses", new=AsyncMock(return_value=None)):
        await reconciler.tick()
        await reconciler.wait_for_steps()

    final = await store.get(submit_res.job_id)
    assert final["status"] == JobStatus.COMPLETED.value
    assert final["result"]["docked"] == 2
    assert len(seen_payloads) == 1
    assert all("sdf" in lig and "smiles" not in lig for lig in seen_payloads[0]["ligands"])


# ---------------------------------------------------------------------------
# 3. Registry & CapabilityPack generalization
# ---------------------------------------------------------------------------


def test_job_status_and_cancel_registered_without_md_service_url(monkeypatch):
    monkeypatch.delenv("MD_SERVICE_URL", raising=False)
    reg = ToolRegistry()
    _register_default_tools(reg)
    names = set(reg.tool_names)
    assert "dock_library" in names
    assert "job_status" in names
    assert "job_cancel" in names
    assert "md_equilibrate" not in names


def test_packs_and_state_inference_generalized_for_docklib():
    screening_pack = PACKS_BY_ID["pharmacophore-and-screening"]
    assert "job_status" in screening_pack.tool_names
    assert "job_cancel" in screening_pack.tool_names

    dock_unlocked = infer_tools_from_state({
        "job_notices": [
            {"id": "j1", "job_type": "DockLib", "status": "completed", "poses_ref": "sdf_1"}
        ]
    })
    assert {"dock_library", "job_status", "job_cancel", "pharmacophore_model"} <= dock_unlocked
    assert "md_equilibrate" not in dock_unlocked

    md_unlocked = infer_tools_from_state({
        "job_notices": [
            {"id": "j2", "job_type": "MDeq", "status": "completed", "trajectory_ref": "dcd_1"}
        ]
    })
    assert {"md_equilibrate", "job_status", "job_cancel"} <= md_unlocked
    assert "pharmacophore_model" not in md_unlocked


# ---------------------------------------------------------------------------
# 4. CPU Vina fallback sizing, timeout alignment, and ReadTimeout formatting
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_flex_residues_uses_small_cpu_chunks_concurrency_one_and_aligned_timeout():
    """flex_residues runs on CPU Vina, so chunks drop to 4, concurrency to 1, and timeout_s < DOCK_TIMEOUT."""
    from api.tools.dock_library import (
        CPU_FLEX_CHUNK_SIZE,
        CPU_STEP_CONCURRENCY,
        DOCK_TIMEOUT,
        VINA_SUBPROCESS_TIMEOUT_MARGIN_S,
    )

    storage = _make_storage()
    receptor = await storage.store(data_type="pdb", content=_receptor_pdb().encode())
    lib_ref = await storage.store(data_type="csv", content=_del_csv(10))

    tool = DockLibraryTool()
    in_flight = 0
    max_in_flight = 0
    chunk_sizes: list[int] = []
    seen_timeouts: list[int] = []

    async def fake_vina(endpoint: str, method: str = "POST", json_data=None, timeout=None):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.01)
        try:
            chunk_sizes.append(len(json_data["ligands"]))
            seen_timeouts.append(json_data["timeout_s"])
            return {
                "success": True,
                "engine": "vina",
                "gpu_accelerated": False,
                "execution_time_ms": 50,
                "results": [
                    {
                        "name": lig["name"],
                        "best_affinity": -7.2,
                        "rotatable_bonds": 4,
                        "poses": [{"rank": 1, "affinity": -7.2, "sdf": SAMPLE_SDF, "pdbqt": "ATOM 1\n"}],
                    }
                    for lig in json_data["ligands"]
                ],
                "errors": [],
            }
        finally:
            in_flight -= 1

    tool._call_service = fake_vina  # type: ignore[method-assign]
    store = InMemoryJobStore()
    reg = ToolRegistry()
    reg.register(tool)
    manager = JobManager(session=None, background_store=store)

    submit_res = await reg.execute(
        "dock_library",
        {
            "receptor_pdb_ref": receptor,
            "library_ref": lib_ref,
            "center_x": 10.0,
            "center_y": 0.0,
            "center_z": 0.0,
            "flex_residues": ["A:255", "A:257"],
        },
        storage=storage,
        session_id=SESSION,
        job_manager=manager,
    )
    assert submit_res.job_id is not None
    assert "CPU Vina mode" in submit_res.data
    assert f"of up to {CPU_FLEX_CHUNK_SIZE}" in submit_res.data
    assert "3 chunk(s)" in submit_res.data  # 4 + 4 + 2

    reconciler = JobReconciler(
        reg, store=store, storage_scope=lambda _sid: _storage_scope_for(storage)
    )
    with patch("api.tools.pose_validation.validate_docked_poses", new=AsyncMock(return_value=None)):
        await reconciler.tick()
        await reconciler.wait_for_steps()

    final = await store.get(submit_res.job_id)
    assert final["status"] == JobStatus.COMPLETED.value
    assert chunk_sizes == [4, 4, 2]
    assert max_in_flight == CPU_STEP_CONCURRENCY == 1
    assert all(t == int(DOCK_TIMEOUT) - VINA_SUBPROCESS_TIMEOUT_MARGIN_S for t in seen_timeouts)


@pytest.mark.asyncio
async def test_ad4_hydrated_uses_cpu_chunk_size_and_concurrency_one():
    """scoring='ad4' / hydrate=True also routes to CPU Vina and chunks at CPU_CHUNK_SIZE (8)."""
    from api.tools.dock_library import CPU_CHUNK_SIZE

    storage = _make_storage()
    receptor = await storage.store(data_type="pdb", content=_receptor_pdb().encode())
    lib_ref = await storage.store(data_type="csv", content=_del_csv(12))

    tool = DockLibraryTool()
    chunk_sizes: list[int] = []

    async def fake_vina(endpoint: str, method: str = "POST", json_data=None, timeout=None):
        chunk_sizes.append(len(json_data["ligands"]))
        return {
            "success": True,
            "engine": "vina",
            "gpu_accelerated": False,
            "execution_time_ms": 40,
            "results": [
                {
                    "name": lig["name"],
                    "best_affinity": -6.8,
                    "rotatable_bonds": 2,
                    "poses": [{"rank": 1, "affinity": -6.8, "sdf": SAMPLE_SDF, "pdbqt": "ATOM 1\n"}],
                }
                for lig in json_data["ligands"]
            ],
            "errors": [],
        }

    tool._call_service = fake_vina  # type: ignore[method-assign]
    store = InMemoryJobStore()
    reg = ToolRegistry()
    reg.register(tool)
    manager = JobManager(session=None, background_store=store)

    submit_res = await reg.execute(
        "dock_library",
        {
            "receptor_pdb_ref": receptor,
            "library_ref": lib_ref,
            "center_x": 10.0,
            "center_y": 0.0,
            "center_z": 0.0,
            "hydrate": True,
        },
        storage=storage,
        session_id=SESSION,
        job_manager=manager,
    )
    assert f"of up to {CPU_CHUNK_SIZE}" in submit_res.data
    reconciler = JobReconciler(
        reg, store=store, storage_scope=lambda _sid: _storage_scope_for(storage)
    )
    with patch("api.tools.pose_validation.validate_docked_poses", new=AsyncMock(return_value=None)):
        await reconciler.tick()
        await reconciler.wait_for_steps()

    final = await store.get(submit_res.job_id)
    assert final["status"] == JobStatus.COMPLETED.value
    assert chunk_sizes == [8, 4]


@pytest.mark.asyncio
async def test_read_timeout_error_message_is_never_blank():
    """httpx.ReadTimeout('') must produce an informative error with type, timeout, and CPU hint."""
    import httpx

    storage = _make_storage()
    receptor = await storage.store(data_type="pdb", content=_receptor_pdb().encode())
    lib_ref = await storage.store(data_type="csv", content=_del_csv(4))

    tool = DockLibraryTool()

    async def timeout_vina(endpoint: str, method: str = "POST", json_data=None, timeout=None):
        raise httpx.ReadTimeout("")

    tool._call_service = timeout_vina  # type: ignore[method-assign]
    store = InMemoryJobStore()
    reg = ToolRegistry()
    reg.register(tool)
    manager = JobManager(session=None, background_store=store)

    submit_res = await reg.execute(
        "dock_library",
        {
            "receptor_pdb_ref": receptor,
            "library_ref": lib_ref,
            "center_x": 10.0,
            "center_y": 0.0,
            "center_z": 0.0,
            "flex_residues": ["A:255"],
        },
        storage=storage,
        session_id=SESSION,
        job_manager=manager,
    )
    reconciler = JobReconciler(
        reg, store=store, storage_scope=lambda _sid: _storage_scope_for(storage)
    )
    await reconciler.tick()
    await reconciler.wait_for_steps()

    final = await store.get(submit_res.job_id)
    assert final["status"] == JobStatus.FAILED.value
    assert "ReadTimeout" in final["error"]
    assert "900s" in final["error"]
    assert "CPU Vina mode" in final["error"]
    # Also verify sync execute() formats empty-message exceptions cleanly.
    sync_tool = DockLibraryTool()
    sync_tool.set_storage(storage)
    sync_tool._call_service = timeout_vina  # type: ignore[method-assign]
    lig_ref = await storage.store(data_type="sdf", content=SAMPLE_SDF.encode())
    sync_res = await sync_tool.execute({
        "receptor_pdb_ref": receptor,
        "ligand_sdf_refs": [lig_ref],
        "names": ["c1"],
        "center_x": 10.0,
        "center_y": 0.0,
        "center_z": 0.0,
        "flex_residues": ["A:255"],
    })
    assert sync_res.content_type == ContentType.ERROR
    assert "ReadTimeout" in sync_res.data
    assert "CPU Vina mode" in sync_res.data


@pytest.mark.asyncio
async def test_posebusters_circuit_breaker_and_truncated_stop():
    """First failed/timed-out batch or server-truncated batch stops remaining batches immediately."""
    results = [
        {
            "compound": f"CMP_{i:03d}",
            "smiles": "CCO",
            "affinity_kcal_mol": -10.0 + i * 0.01,
            "poses": [{"rank": 1, "affinity": -10.0 + i * 0.01, "sdf": SAMPLE_SDF, "pdbqt": "ATOM 1\n"}],
        }
        for i in range(150)
    ]

    # 1. Batch 1 fails (returns None) -> circuit breaker trips; batch 2 and 3 must never run.
    calls = 0

    async def fail_first(*args, **kwargs):
        nonlocal calls
        calls += 1
        return None

    with patch("api.tools.pose_validation.validate_docked_poses", side_effect=fail_first):
        out = await _validate_poses_batched(_receptor_pdb(), results, batch_size=50)
    assert out is None
    assert calls == 1

    # 2. Batch 1 returns truncated=True -> stop immediately and keep partial results.
    calls = 0

    async def trunc_first(receptor_pdb, ligands, **kwargs):
        nonlocal calls
        calls += 1
        return {
            "total": 10,
            "passed": 9,
            "failed": 1,
            "truncated": True,
            "results": [
                {"name": lig["name"], "passes_all": True, "failed_checks": []}
                for lig in ligands[:10]
            ],
        }

    with patch("api.tools.pose_validation.validate_docked_poses", side_effect=trunc_first):
        out = await _validate_poses_batched(_receptor_pdb(), results, batch_size=50)
    assert out is not None
    assert calls == 1
    assert out["total"] == 10
    assert out["truncated"] is True


@pytest.mark.asyncio
async def test_reconciler_collect_emits_finalizing_phase_and_caps_chunk_fraction():
    """Chunk progress stays <= 0.95 and _collect transitions to phase='finalizing' before tool.collect()."""
    storage = _make_storage()
    receptor = await storage.store("pdb", _receptor_pdb().encode())
    lib_ref = await storage.store("csv", _del_csv(6, include_names=True))

    tool = DockLibraryTool()
    seen_during_collect: list[dict[str, Any]] = []

    async def fake_vina(endpoint: str, method: str, json_data: dict, timeout: float):
        rows = [
            {
                "name": lig["name"],
                "best_affinity": -9.5,
                "rotatable_bonds": 2,
                "poses": [{"rank": 1, "affinity": -9.5, "sdf": SAMPLE_SDF, "pdbqt": "ATOM 1\n"}],
            }
            for lig in json_data["ligands"]
        ]
        return {"success": True, "engine": "unidock", "gpu_accelerated": True, "results": rows, "errors": []}

    tool._call_service = fake_vina  # type: ignore[method-assign]
    store = InMemoryJobStore()
    reg = ToolRegistry()
    reg.register(tool)
    manager = JobManager(session=None, background_store=store)

    orig_collect = tool.collect

    async def spy_collect(job, st, poll):
        live_row = await store.get(job["id"])
        seen_during_collect.append(dict(live_row))
        return await orig_collect(job, st, poll)

    tool.collect = spy_collect  # type: ignore[method-assign]

    submit_res = await reg.execute(
        "dock_library",
        {
            "receptor_pdb_ref": receptor,
            "library_ref": lib_ref,
            "center_x": 10.0,
            "center_y": 0.0,
            "center_z": 0.0,
        },
        storage=storage,
        session_id=SESSION,
        job_manager=manager,
    )
    reconciler = JobReconciler(
        reg, store=store, storage_scope=lambda _sid: _storage_scope_for(storage)
    )
    with patch("api.tools.pose_validation.validate_docked_poses", new=AsyncMock(return_value=None)):
        await reconciler.tick()
        await reconciler.wait_for_steps()

    assert len(seen_during_collect) == 1
    mid = seen_during_collect[0]
    assert mid["status"] == JobStatus.RUNNING.value
    assert mid["progress"]["phase"] == "finalizing"
    assert mid["progress"]["fraction"] <= 0.98
    assert "finalizing" in describe_job(mid).lower()

    # Check chunk progress cap helper directly
    p_full = DockLibraryTool._build_step_progress(
        {"0": {"compounds_in_chunk": 6, "docked": 6, "failed": 0, "best_affinity": -9.5, "best_compound": "DEL_0001", "preview_count": 6}},
        total_chunks=1,
        total_compounds=6,
        receptor_ref=receptor,
    )
    assert p_full["fraction"] == CHUNK_PROGRESS_MAX_FRACTION
    assert p_full["best_compound"] == "DEL_0001"
    assert p_full["preview_count"] == 6


def test_sample_chunk_poses_and_stamp_sdf_title():
    """Uniform per-chunk sampler always picks chunk best first and spaces remaining slots deterministically."""
    rows = [
        {
            "compound": f"CMP_{i:02d}",
            "smiles": "CCO",
            "affinity_kcal_mol": -11.5 if i == 17 else round(-7.0 - (i % 10) * 0.2, 2),
            "poses": [{"rank": 1, "affinity": -11.5 if i == 17 else -7.0, "sdf": SAMPLE_SDF, "rotatable_bonds": 4}],
        }
        for i in range(64)
    ]
    sampled = sample_chunk_poses(rows, chunk_index=2, max_samples=PREVIEW_SAMPLES_PER_CHUNK)
    assert len(sampled) == PREVIEW_SAMPLES_PER_CHUNK
    assert sampled[0]["compound"] == "CMP_17"
    assert sampled[0]["is_chunk_best"] is True
    assert sampled[0]["chunk_index"] == 2
    assert sampled[0]["sdf"].splitlines()[0] == "CMP_17"
    # Counts line stays on line 4 (index 3)
    assert "V2000" in sampled[0]["sdf"].splitlines()[3]
    # All sampled compounds are distinct and deterministic
    assert len({s["compound"] for s in sampled}) == PREVIEW_SAMPLES_PER_CHUNK
    assert [s["compound"] for s in sampled] == [
        s["compound"] for s in sample_chunk_poses(rows, chunk_index=2, max_samples=PREVIEW_SAMPLES_PER_CHUNK)
    ]

    # Edge cases: empty, <K, and single element
    assert sample_chunk_poses([], chunk_index=0) == []
    small = sample_chunk_poses(rows[:3], chunk_index=0, max_samples=6)
    assert len(small) == 3
    one = sample_chunk_poses(rows[:1], chunk_index=0, max_samples=6)
    assert len(one) == 1 and one[0]["is_chunk_best"] is True

    # stamp_sdf_title handles leading blank title line without shifting counts line
    blank_title_sdf = "\n  RDKit 3D\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0 0 0 C\nM  END\n"
    stamped = stamp_sdf_title(blank_title_sdf, "MY_LIG")
    assert stamped.splitlines()[0] == "MY_LIG"
    assert "V2000" in stamped.splitlines()[3]


@pytest.mark.asyncio
async def test_dock_preview_incremental_save_pose_and_completion_enrichment():
    """Live preview polls only new shards, handles mid-run save-pose non-ephemerally, and enriches on completion."""
    storage = _make_storage()
    receptor = await storage.store("pdb", _receptor_pdb().encode())
    lib_ref = await storage.store("csv", _del_csv(10, include_names=True))

    tool = DockLibraryTool()

    async def fake_vina(endpoint: str, method: str, json_data: dict, timeout: float):
        rows = []
        for idx, lig in enumerate(json_data["ligands"]):
            aff = round(-10.5 + idx * 0.25, 2)
            rows.append({
                "name": lig["name"],
                "best_affinity": aff,
                "rotatable_bonds": 3,
                "poses": [{"rank": 1, "affinity": aff, "sdf": SAMPLE_SDF, "pdbqt": "ATOM 1\n"}],
            })
        return {"success": True, "engine": "unidock", "gpu_accelerated": True, "results": rows, "errors": []}

    tool._call_service = fake_vina  # type: ignore[method-assign]
    store = InMemoryJobStore()
    reg = ToolRegistry()
    reg.register(tool)
    manager = JobManager(session=None, background_store=store)

    submit_res = await reg.execute(
        "dock_library",
        {
            "receptor_pdb_ref": receptor,
            "library_ref": lib_ref,
            "center_x": 10.0,
            "center_y": 0.0,
            "center_z": 0.0,
        },
        storage=storage,
        session_id=SESSION,
        job_manager=manager,
    )
    job_id = submit_res.job_id
    queued = await store.get(job_id)

    # 1. Before any chunk completes, include_receptor=True still returns receptor + center + box_size
    preview0 = await DockLibraryTool.get_dock_preview(
        queued, storage, after=-1, include_receptor=True, mode="live"
    )
    assert preview0["receptor_ref"] == receptor
    assert "ATOM" in preview0["receptor_pdb"]
    assert preview0["center"] == [10.0, 0.0, 0.0]
    assert preview0["frames"] == []

    # 2. Run step() directly (before collect()) so shard exists while running
    step_out = await tool.step(queued, storage)
    assert step_out.done is True
    await store.update(job_id, status=JobStatus.RUNNING, progress=step_out.progress, result=step_out.checkpoint)
    running = await store.get(job_id)

    preview1 = await DockLibraryTool.get_dock_preview(running, storage, after=-1, mode="live")
    assert len(preview1["frames"]) == PREVIEW_SAMPLES_PER_CHUNK
    assert preview1["frames"][0]["seq"] == 0
    assert preview1["frames"][0]["is_chunk_best"] is True
    assert preview1["cursor"] == PREVIEW_SAMPLES_PER_CHUNK - 1

    # Incremental poll with after=cursor returns zero duplicate frames
    preview_empty = await DockLibraryTool.get_dock_preview(
        running, storage, after=preview1["cursor"], mode="live"
    )
    assert preview_empty["frames"] == []

    # 3. Mid-run save_dock_pose stores a non-ephemeral SDF artifact
    chosen = preview1["frames"][0]["compound"]
    saved = await DockLibraryTool.save_dock_pose(running, storage, compound=chosen, chunk_index=0)
    assert saved["reference"].startswith("sdf_")
    assert saved["compound"] == chosen
    saved_bytes = await storage.retrieve(saved["reference"])
    assert saved_bytes.decode("utf-8").splitlines()[0] == chosen

    # 4. Complete collect() -> shards deleted, saved pose survives, enrichment & ranked work
    with patch("api.tools.pose_validation.validate_docked_poses", new=AsyncMock(return_value=None)):
        report = await tool.collect(running, storage, JobPoll(status="completed", progress=running["progress"]))
    await store.update(job_id, status=JobStatus.COMPLETED, result=report)
    completed = await store.get(job_id)

    # Saved pose survived ephemeral shard cleanup
    assert await storage.retrieve(saved["reference"]) == saved_bytes

    # Enriched live response maps every compound to permanent pose_ref and rank
    enriched = await DockLibraryTool.get_dock_preview(completed, storage, after=-1, mode="live")
    assert chosen in enriched["pose_meta_by_compound"]
    assert enriched["pose_meta_by_compound"][chosen]["pose_ref"].startswith("sdf_")

    # Ranked review returns all 10 poses ordered by affinity
    ranked = await DockLibraryTool.get_dock_preview(completed, storage, after=-1, mode="ranked", limit=20)
    assert len(ranked["frames"]) == 10
    affs = [f["affinity_kcal_mol"] for f in ranked["frames"]]
    assert affs == sorted(affs)
    assert ranked["frames"][0]["pose_ref"].startswith("sdf_")


