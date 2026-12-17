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

"""MD tools against a stand-in md service, and their defaults against the real file."""

import asyncio
import json
import time
from pathlib import Path

import httpx
import pytest
import yaml

from api.jobs.store import InMemoryJobStore
from api.storage import ArtifactTooLargeError
from api.storage.blobs import MemoryBlobs
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import MD_ARTIFACT_MAX_BYTES, DataStorageService
from api.tools.base import INVALID_ARGUMENTS, BackgroundSubmitError, ContentType, JobPoll, _session_id_ctx, _storage_ctx
from api.tools.md import BLOB_TRAJECTORY_MAX_BYTES, DOCUMENTED_DEFAULTS, JobCancelTool, JobStatusTool, MDEquilibrateTool, MDGetDefaultsTool, MDSimulateTool, engine_version, md_service_url
from api.tools.registry import ToolRegistry, _register_default_tools

DEFAULTS_FILE = Path(__file__).resolve().parents[4] / "services" / "md" / "md_defaults.yaml"
SESSION = "sess_md"
UBQ = b"ATOM      1  N   MET A   1      27.340  24.430   2.614  1.00  9.67           N\nEND\n"


class FakeMDService:
    """The md service's HTTP surface, recording what it was sent."""

    def __init__(self, gpu=None):
        self.posted = []
        self.jobs = {}
        self.gpu = gpu
        self.info_calls = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/info" and self.gpu is not None:
            self.info_calls += 1
            return httpx.Response(200, json={"platforms": ["CPU"], "gpu": self.gpu or None})
        if request.method == "POST" and path == "/jobs":
            body = json.loads(request.content)
            self.posted.append(body)
            if body.get("parameters", {}).get("integrator", {}).get("temp"):
                return httpx.Response(422, json={"detail": "Invalid parameters: unknown parameter 'integrator.temp'"})
            self.jobs["up-1"] = {"status": "completed"}
            return httpx.Response(202, json={
                "id": "up-1", "status": "queued", "queue_position": 0,
                "resolved_parameters": {"integrator": {"temperature_k": 300.0},
                                        "solvent": {"implicit": {"model": "GBn2"}},
                                        "equilibration": {"stages": [{"duration_ps": 10}, {"duration_ps": 100.0}]}},
            })
        if path == "/jobs/up-1":
            return httpx.Response(200, json={
                "id": "up-1", "status": "running", "queue_position": -1,
                "progress": {"fraction": 0.5, "platform": "CPU"},
                "warnings": [{"code": "cpu_fallback", "message": "slow"}],
                "resolved_parameters": {"x": 1}, "seed": 7, "openmm_version": "8.6.1",
                "result": {"atoms": 24302, "trajectory_atoms": 1231, "frames": 100, "platform": "CPU",
                           "device": "CPU (48 threads)", "forcefield": ["amberfb15.xml", "tip3pfb.xml"],
                           "preparation": {"solvent": "explicit", "box_shape": "dodecahedron", "waters": 7213,
                                           "ions": {"Na+": 24, "Cl-": 24}},
                           "convergence": {"passed": True, "checks": [
                               {"name": "density_g_ml", "value": 1.021, "limit": [0.98, 1.04], "passed": True}]}},
            })
        if path.startswith("/jobs/gone"):
            return httpx.Response(404, json={"detail": "No such job"})
        if path == "/jobs/up-1/outputs/topology":
            return httpx.Response(200, content=b"ATOM topology")
        if path == "/jobs/up-1/outputs/trajectory":
            return httpx.Response(200, content=b"\x54\x00\x00\x00CORD")
        if path == "/jobs/up-1/outputs/state":
            return httpx.Response(200, content=b'#"Step","Time (ps)"\n250,1.0\n')
        if path == "/jobs/up-1/outputs/system":
            return httpx.Response(200, content=b"CRYST1 system")
        if path == "/jobs/up-1/outputs/checkpoint":
            return httpx.Response(200, content=b"<State/>")
        if path == "/jobs/up-1/latest-frame":
            return httpx.Response(200, text="ATOM latest")
        if path == "/defaults":
            return httpx.Response(200, json={"path": "md_defaults.yaml", "defaults": {"prep": {"ph": 7.4}}})
        return httpx.Response(404, json={"detail": "not found"})


@pytest.fixture
def service():
    return FakeMDService()


@pytest.fixture
def storage():
    scoped = SessionScopedStorage(DataStorageService(repository=InMemoryDataArtifactRepository()), SESSION)
    token = _storage_ctx.set(scoped)
    session_token = _session_id_ctx.set(SESSION)
    yield scoped
    _storage_ctx.reset(token)
    _session_id_ctx.reset(session_token)


def tool_for(service, cls=MDEquilibrateTool):
    tool = cls()
    tool.transport = httpx.MockTransport(service.handler)
    return tool


def _lookup(tree, path):
    for key in path:
        tree = tree[key]
    return tree


@pytest.mark.skipif(not DEFAULTS_FILE.exists(), reason="services/md is not in this checkout")
def test_the_defaults_the_schema_quotes_are_the_ones_in_md_defaults_yaml():
    defaults = yaml.safe_load(DEFAULTS_FILE.read_text())
    for path, documented in DOCUMENTED_DEFAULTS.items():
        assert _lookup(defaults, path) == documented, f"{'.'.join(map(str, path))} drifted"


def test_md_tools_are_offered_only_where_an_md_service_is_deployed(monkeypatch):
    monkeypatch.delenv("MD_SERVICE_URL", raising=False)
    without = ToolRegistry()
    _register_default_tools(without)
    assert not {"md_equilibrate", "md_simulate", "md_get_defaults"} & set(without.tool_names)
    # job_status and job_cancel are registered unconditionally whenever any
    # BackgroundTool (e.g. dock_library) is registered.
    assert {"job_status", "job_cancel"} <= set(without.tool_names)

    monkeypatch.setenv("MD_SERVICE_URL", "http://md:8000")
    with_md = ToolRegistry()
    _register_default_tools(with_md)
    assert {"md_equilibrate", "md_simulate", "md_get_defaults", "job_status", "job_cancel"} <= set(with_md.tool_names)


def test_only_the_first_md_url_is_used_because_jobs_live_on_one_instance(monkeypatch):
    monkeypatch.setenv("MD_SERVICE_URL", "http://md-a:8000/, http://md-b:8000")
    assert md_service_url() == "http://md-a:8000"


@pytest.mark.asyncio
class TestSubmit:
    async def test_sends_the_structure_and_only_what_the_model_set(self, service, storage):
        ref = await storage.store("pdb", UBQ)
        submitted = await tool_for(service).submit({"structure_ref": ref, "duration_ps": 1000})

        [body] = service.posted
        assert body == {"job_type": "MDeq", "structure_pdb": UBQ.decode(), "duration_ps": 1000,
                        "max_trajectory_bytes": MD_ARTIFACT_MAX_BYTES}
        assert submitted.upstream_id == "up-1"
        assert "300.0 K" in submitted.message and "GBn2" in submitted.message

    async def test_with_a_blob_store_the_trajectory_may_be_far_larger(self, service):
        storage = SessionScopedStorage(
            DataStorageService(repository=InMemoryDataArtifactRepository(), blobs=MemoryBlobs()), SESSION
        )
        token = _storage_ctx.set(storage)
        try:
            ref = await storage.store("pdb", UBQ)
            await tool_for(service).submit({"structure_ref": ref})
        finally:
            _storage_ctx.reset(token)

        assert service.posted[0]["max_trajectory_bytes"] == BLOB_TRAJECTORY_MAX_BYTES > MD_ARTIFACT_MAX_BYTES

    async def test_explicit_solvent_without_a_gpu_waits_for_the_user_to_agree(self, storage):
        service = FakeMDService(gpu=False)
        ref = await storage.store("pdb", UBQ)
        with pytest.raises(BackgroundSubmitError, match="allow_cpu=true") as refused:
            await tool_for(service).submit({"structure_ref": ref})
        assert refused.value.invalid_arguments and "implicit" in str(refused.value)
        assert service.posted == []

        await tool_for(service).submit({"structure_ref": ref, "allow_cpu": True})
        await tool_for(service).submit({"structure_ref": ref, "solvent": "implicit"})
        assert len(service.posted) == 2 and service.info_calls == 1

    async def test_with_a_gpu_explicit_solvent_just_runs(self, storage):
        service = FakeMDService(gpu={"platform": "CUDA", "device": "RTX"})
        ref = await storage.store("pdb", UBQ)
        await tool_for(service).submit({"structure_ref": ref})
        assert len(service.posted) == 1 and "parameters" not in service.posted[0]

    async def test_the_solvent_shortcut_sets_the_model_and_refuses_a_contradiction(self, service, storage):
        ref = await storage.store("pdb", UBQ)
        await tool_for(service).submit({"structure_ref": ref, "solvent": "implicit",
                                        "parameters": {"solvent": {"implicit": {"model": "OBC2"}}}})
        assert service.posted[0]["parameters"]["solvent"] == {"model": "implicit", "implicit": {"model": "OBC2"}}
        with pytest.raises(BackgroundSubmitError, match="contradicts") as caught:
            await tool_for(service).submit({"structure_ref": ref, "solvent": "implicit",
                                            "parameters": {"solvent": {"model": "explicit"}}})
        assert caught.value.invalid_arguments

    async def test_refused_parameters_are_invalid_arguments(self, service, storage):
        ref = await storage.store("pdb", UBQ)
        with pytest.raises(BackgroundSubmitError, match="integrator.temp") as caught:
            await tool_for(service).submit({"structure_ref": ref, "parameters": {"integrator": {"temp": 1}}})
        assert caught.value.invalid_arguments

    async def test_a_reference_from_another_session_is_not_found(self, service, storage):
        with pytest.raises(BackgroundSubmitError, match="fetch_and_clean_pdb") as caught:
            await tool_for(service).submit({"structure_ref": "pdb_deadbeef"})
        assert caught.value.invalid_arguments
        assert service.posted == []

    async def test_a_non_pdb_reference_is_refused_before_the_service(self, service, storage):
        with pytest.raises(BackgroundSubmitError, match="pdb reference"):
            await tool_for(service).submit({"structure_ref": "sdf_abc12345"})


@pytest.mark.asyncio
class TestPollAndCollect:
    async def test_poll_carries_progress_and_warnings(self, service):
        poll = await tool_for(service).poll("up-1")
        assert poll.status == "running"
        assert poll.progress["fraction"] == 0.5
        assert poll.warnings[0]["code"] == "cpu_fallback"

    async def test_a_job_the_service_does_not_know_is_missing(self, service):
        assert (await tool_for(service).poll("gone")).status == "missing"

    async def test_collect_stores_five_artifacts_with_provenance(self, service, storage):
        tool = tool_for(service)
        poll = await tool.poll("up-1")
        job = {"id": "job-1", "upstream_job_id": "up-1", "arguments": {"structure_ref": "pdb_abc12345"}}

        result = await tool.collect(job, storage, poll)

        assert [r.rsplit("_", 1)[0] for r in result["artifact_refs"]] == ["pdb", "dcd", "csv", "pdb", "openmm_state"]
        content, metadata = await storage.retrieve_with_metadata(result["trajectory_ref"])
        assert content.endswith(b"CORD")
        assert metadata["topology_ref"] == result["topology_ref"] and metadata["atoms"] == 1231
        assert metadata["provenance"]["input_refs"] == ["pdb_abc12345"]
        assert metadata["provenance"]["parameters"]["seed"] == 7
        assert metadata["provenance"]["parameters"]["forcefield"] == ["amberfb15.xml", "tip3pfb.xml"]
        checkpoint, checkpoint_meta = await storage.retrieve_with_metadata(result["checkpoint_ref"])
        assert checkpoint == b"<State/>" and checkpoint_meta["system_ref"] == result["system_ref"]
        assert await storage.retrieve(result["system_ref"]) == b"CRYST1 system"
        assert result["frames"] == 100 and result["platform"] == "CPU"
        assert result["convergence"]["passed"] is True and result["preparation"]["waters"] == 7213

    async def test_with_a_blob_store_outputs_go_straight_there(self, service):
        blobs = MemoryBlobs()
        storage = SessionScopedStorage(
            DataStorageService(repository=InMemoryDataArtifactRepository(), blobs=blobs), SESSION
        )
        outputs = {"topology": b"ATOM topology", "trajectory": b"CORD" * 100, "state": b"#Step\n",
                   "system": b"CRYST1 system", "checkpoint": b"<State/>"}

        def upload(request):
            urls = json.loads(request.content)["urls"]
            for name, url in urls.items():
                blobs.objects[url.removeprefix("memory-presigned://")] = (outputs[name], 0.0)
            return httpx.Response(200, json={"sizes": {n: len(outputs[n]) for n in urls}})

        def handler(request):
            if request.url.path == "/jobs/up-1/upload":
                return upload(request)
            assert "/outputs/" not in request.url.path, "the backend must not download outputs"
            return service.handler(request)

        tool = MDEquilibrateTool()
        tool.transport = httpx.MockTransport(handler)
        poll = await tool.poll("up-1")
        job = {"id": "job-1", "upstream_job_id": "up-1", "arguments": {"structure_ref": "pdb_abc12345"}}

        result = await tool.collect(job, storage, poll)

        assert await storage.retrieve(result["trajectory_ref"]) == b"CORD" * 100
        _, metadata = await storage.retrieve_with_metadata(result["trajectory_ref"])
        assert metadata["topology_ref"] == result["topology_ref"]
        assert metadata["provenance"]["input_refs"] == ["pdb_abc12345"]
        assert {k.split("/")[1] for k in blobs.objects} == {SESSION} and len(blobs.objects) == 5
        assert await storage.retrieve(result["checkpoint_ref"]) == b"<State/>"

    async def test_latest_frame_is_passed_through(self, service):
        assert await tool_for(service).latest_frame("up-1") == "ATOM latest"
        assert await tool_for(service).latest_frame("gone") is None


@pytest.mark.asyncio
async def test_md_get_defaults_returns_the_services_file(service):
    result = await tool_for(service, MDGetDefaultsTool).execute({})
    assert result.content_type == ContentType.JSON
    assert result.data == {"prep": {"ph": 7.4}}


@pytest.mark.asyncio
class TestJobStatus:
    async def _job(self, store, session_id=SESSION, **fields):
        row = await store.create(tool_name="md_equilibrate", arguments={}, session_id=session_id, request_id=None,
                                 job_type="MDeq", upstream_job_id="up-1", progress={})
        await store.update(row["id"], **fields)
        return row["id"]

    async def test_a_finished_job_names_its_outputs(self, storage):
        store = InMemoryJobStore()
        job_id = await self._job(store, status="completed", result={
            "topology_ref": "pdb_1", "trajectory_ref": "dcd_1", "state_ref": "csv_1", "frames": 100, "atoms": 1231,
        })
        tool = JobStatusTool()
        tool.store = store

        result = await tool.execute({"job_id": job_id})

        assert "completed" in result.data and "dcd_1" in result.data and "Task strip" in result.data

    async def test_a_finished_explicit_job_reports_its_box_and_convergence(self, storage):
        store = InMemoryJobStore()
        job_id = await self._job(store, status="completed", result={
            "topology_ref": "pdb_1", "trajectory_ref": "dcd_1", "system_ref": "pdb_2", "checkpoint_ref": "openmm_state_1",
            "frames": 500, "atoms": 24302, "trajectory_atoms": 1231,
            "preparation": {"solvent": "explicit", "atoms": 24302, "waters": 7213, "ions": {"Na+": 24, "Cl-": 24},
                            "box_shape": "dodecahedron", "box_volume_nm3": 231.4},
            "convergence": {"passed": False, "checks": [
                {"name": "density_g_ml", "value": 1.02, "limit": [0.98, 1.04], "passed": True},
                {"name": "volume_drift_percent", "value": 2.3, "limit": 1.0, "passed": False}]},
        })
        tool = JobStatusTool()
        tool.store = store

        text = (await tool.execute({"job_id": job_id})).data

        assert "7213 waters" in text and "24 Na+" in text and "dodecahedron" in text
        assert "1231 protein atoms" in text and "openmm_state_1" in text
        assert "Convergence FAILED" in text and "volume_drift_percent 2.3 FAILED" in text

    async def test_progress_and_warnings_are_reported_while_running(self, storage):
        store = InMemoryJobStore()
        job_id = await self._job(store, status="running", progress={
            "phase": "nvt", "fraction": 0.25, "warnings": [{"code": "cpu_fallback", "message": "slow"}],
        })
        tool = JobStatusTool()
        tool.store = store

        text = (await tool.execute({"job_id": job_id})).data

        assert "25% done" in text and "cpu_fallback" in text

    async def test_another_sessions_job_is_not_found(self, storage):
        store = InMemoryJobStore()
        job_id = await self._job(store, session_id="sess_other")
        tool = JobStatusTool()
        tool.store = store

        result = await tool.execute({"job_id": job_id})

        assert result.content_type == ContentType.ERROR
        assert result.metadata.get(INVALID_ARGUMENTS) is True

    async def test_wait_seconds_returns_as_soon_as_the_status_changes(self, storage, monkeypatch):
        import api.tools.md as md

        monkeypatch.setattr(md, "STATUS_WAIT_POLL_S", 0.01)
        store = InMemoryJobStore()
        job_id = await self._job(store, status="running")
        tool = JobStatusTool()
        tool.store = store

        async def finish_soon():
            await asyncio.sleep(0.05)
            await store.update(job_id, status="completed", result={"trajectory_ref": "dcd_1"})

        finisher = asyncio.create_task(finish_soon())
        started = time.monotonic()
        result = await tool.execute({"job_id": job_id, "wait_seconds": 30})
        await finisher

        assert result.metadata["status"] == "completed"
        assert time.monotonic() - started < 5
        assert store.jobs[job_id]["notified_at"] is not None

    async def test_wait_seconds_is_capped_and_a_running_job_is_not_marked_told(self, storage, monkeypatch):
        import api.tools.md as md

        monkeypatch.setattr(md, "MAX_STATUS_WAIT_S", 0.05)
        monkeypatch.setattr(md, "STATUS_WAIT_POLL_S", 0.01)
        store = InMemoryJobStore()
        job_id = await self._job(store, status="running")
        tool = JobStatusTool()
        tool.store = store

        result = await tool.execute({"job_id": job_id, "wait_seconds": 3600})

        assert result.metadata["status"] == "running"
        assert store.jobs[job_id]["notified_at"] is None

    async def test_show_live_on_a_running_job_points_the_viewer_at_it(self, storage):
        store = InMemoryJobStore()
        job_id = await self._job(store, status="running")
        tool = JobStatusTool()
        tool.store = store

        result = await tool.execute({"job_id": job_id, "show": "live"})

        assert result.metadata["visualization_events"] == [
            {"type": "visualize_trajectory", "job_id": job_id, "mode": "live"}]
        assert "following the job live" in result.data

    async def test_show_live_on_a_finished_job_plays_it_instead(self, storage):
        store = InMemoryJobStore()
        job_id = await self._job(store, status="completed", result={"trajectory_ref": "dcd_1"})
        tool = JobStatusTool()
        tool.store = store

        result = await tool.execute({"job_id": job_id, "show": "live"})

        assert result.metadata["visualization_events"][0]["mode"] == "play"
        assert "has finished" in result.data

    async def test_show_play_on_a_running_job_follows_it_live(self, storage):
        store = InMemoryJobStore()
        job_id = await self._job(store, status="running")
        tool = JobStatusTool()
        tool.store = store

        result = await tool.execute({"job_id": job_id, "show": "play"})

        assert result.metadata["visualization_events"][0]["mode"] == "live"

    async def test_nothing_is_shown_unasked_or_without_a_trajectory(self, storage):
        store = InMemoryJobStore()
        running = await self._job(store, status="running")
        failed = await self._job(store, status="failed", error="boom")
        queued = await self._job(store, status="pending")
        tool = JobStatusTool()
        tool.store = store

        assert "visualization_events" not in (await tool.execute({"job_id": running})).metadata
        for job_id in (failed, queued):
            result = await tool.execute({"job_id": job_id, "show": "live"})
            assert "visualization_events" not in result.metadata

    async def test_show_on_another_sessions_job_shows_nothing(self, storage):
        store = InMemoryJobStore()
        job_id = await self._job(store, session_id="sess_other", status="running")
        tool = JobStatusTool()
        tool.store = store

        result = await tool.execute({"job_id": job_id, "show": "live"})

        assert result.content_type == ContentType.ERROR
        assert "visualization_events" not in result.metadata

    async def test_an_unknown_show_mode_is_rejected(self, storage):
        store = InMemoryJobStore()
        job_id = await self._job(store, status="running")
        tool = JobStatusTool()
        tool.store = store

        result = await tool.execute({"job_id": job_id, "show": "movie"})

        assert result.metadata.get(INVALID_ARGUMENTS) is True

    async def test_job_cancel_stops_a_running_job_through_its_tool(self, storage):
        store = InMemoryJobStore()
        job_id = await self._job(store, status="running")
        cancelled = []

        class Service(MDEquilibrateTool):
            async def cancel(self, upstream_id):
                cancelled.append(upstream_id)

        tool = JobCancelTool()
        tool.store, tool.registry = store, {"md_equilibrate": Service()}

        result = await tool.execute({"job_id": job_id})

        assert cancelled == ["up-1"]
        assert result.metadata["status"] == "cancelled" and "cancelled" in result.data

    async def test_job_cancel_cannot_reach_another_sessions_job(self, storage):
        store = InMemoryJobStore()
        job_id = await self._job(store, session_id="sess_other", status="running")
        tool = JobCancelTool()
        tool.store, tool.registry = store, {}

        result = await tool.execute({"job_id": job_id})

        assert result.metadata.get(INVALID_ARGUMENTS) is True
        assert store.jobs[job_id]["status"] == "running"


@pytest.mark.asyncio
async def test_a_trajectory_over_the_interim_cap_is_refused_by_storage():
    service = DataStorageService(repository=InMemoryDataArtifactRepository())
    await service.store("dcd", b"x" * MD_ARTIFACT_MAX_BYTES)
    with pytest.raises(ArtifactTooLargeError, match="trajectory interval"):
        await service.store("dcd", b"x" * (MD_ARTIFACT_MAX_BYTES + 1))
    # Only the MD types are capped; the interim limit is not a general one.
    await service.store("pdb", b"x" * (MD_ARTIFACT_MAX_BYTES + 1))


def test_job_poll_defaults_are_empty():
    poll = JobPoll("queued")
    assert poll.progress == {} and poll.warnings == [] and poll.error is None


class FakeMDsmService(FakeMDService):
    """The md service as an MDsm sees it: chunk uploads, deletes."""

    def __init__(self, blobs=None):
        super().__init__()
        self.uploads = []
        self.deleted = []
        self.blobs = blobs

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/jobs":
            body = json.loads(request.content)
            self.posted.append(body)
            return httpx.Response(202, json={
                "id": f"sm-{len(self.posted)}", "status": "queued", "queue_position": 0,
                "resolved_parameters": {"production": {"duration_ns": body.get("duration_ns", 100.0), "ensemble": "NPT",
                                                       "timestep_fs": 4.0, "trajectory_atoms": "all",
                                                       "trajectory_interval_ps": 10.0, "chunk_ns": 10.0}},
            })
        if request.method == "POST" and path.endswith("/upload"):
            urls = json.loads(request.content)["urls"]
            self.uploads.append(sorted(urls))
            if self.blobs is not None:
                for name, url in urls.items():
                    self.blobs.objects[url.removeprefix("memory-presigned://")] = (name.encode(), 0.0)
            return httpx.Response(200, json={"sizes": {name: 100 for name in urls}})
        if request.method == "DELETE":
            self.deleted.append(path)
            return httpx.Response(200, json={"deleted": True})
        return super().handler(request)


@pytest.fixture
def blob_storage():
    scoped = SessionScopedStorage(
        DataStorageService(repository=InMemoryDataArtifactRepository(), blobs=MemoryBlobs()), SESSION)
    token = _storage_ctx.set(scoped)
    session_token = _session_id_ctx.set(SESSION)
    yield scoped
    _storage_ctx.reset(token)
    _session_id_ctx.reset(session_token)


RESOLVED_MDEQ = {"prep": {"forcefield": {"protein": "amberfb15.xml"}}, "solvent": {"model": "explicit"},
                 "system": {"nonbonded_cutoff_nm": 0.9}, "integrator": {"temperature_k": 300.0},
                 "barostat": {"pressure_bar": 1.0}, "equilibration": {"x": 1}}


async def equilibrated(storage):
    system_ref = await storage.store("pdb", b"CRYST1 system")
    checkpoint_ref = await storage.store("openmm_state", b"<State/>", metadata={
        "system_ref": system_ref, "provenance": {"parameters": {"resolved_parameters": RESOLVED_MDEQ}}})
    return system_ref, checkpoint_ref


def simulate_tool(service, store=None):
    tool = MDSimulateTool()
    tool.transport = httpx.MockTransport(service.handler)
    tool.store = store or InMemoryJobStore()
    return tool


async def mdeq_row(store, status, checkpoint_ref=None, session_id=SESSION):
    row = await store.create(tool_name="md_equilibrate", arguments={}, session_id=session_id, request_id=None,
                             job_type="MDeq", upstream_job_id="up-1", progress={})
    await store.update(row["id"], status=status, result={"checkpoint_ref": checkpoint_ref})
    return row["id"]


@pytest.mark.asyncio
class TestSimulate:
    async def test_it_continues_the_equilibrated_system_with_the_same_settings(self, blob_storage):
        service = FakeMDsmService()
        system_ref, checkpoint_ref = await equilibrated(blob_storage)

        submitted = await simulate_tool(service).submit({
            "checkpoint_ref": checkpoint_ref, "duration_ns": 20, "trajectory_interval_ps": 5,
            "parameters": {"production": {"trajectory_atoms": "solute"}, "integrator": {"friction_per_ps": 2.0}},
        })

        [body] = service.posted
        assert body["job_type"] == "MDsm" and body["structure_pdb"] == "CRYST1 system"
        assert body["state_xml"] == "<State/>"
        assert body["duration_ns"] == 20 and body["trajectory_interval_ps"] == 5
        assert body["parameters"]["prep"] == RESOLVED_MDEQ["prep"] and "equilibration" not in body["parameters"]
        assert body["parameters"]["integrator"] == {"temperature_k": 300.0, "friction_per_ps": 2.0}
        assert body["parameters"]["production"] == {"trajectory_atoms": "solute"}
        assert 0 < body["max_trajectory_bytes"] <= await blob_storage.remaining_quota()
        assert submitted.upstream_id == "sm-1" and "20" in submitted.message

    async def test_an_mdeq_job_id_waits_while_it_runs_and_is_refused_when_it_failed(self, blob_storage):
        store = InMemoryJobStore()
        _, checkpoint_ref = await equilibrated(blob_storage)
        tool = simulate_tool(FakeMDsmService(), store)

        running = await mdeq_row(store, "running")
        done = await mdeq_row(store, "completed", checkpoint_ref)
        failed = await mdeq_row(store, "failed")
        theirs = await mdeq_row(store, "completed", checkpoint_ref, session_id="sess_other")

        assert await tool.dependency({"mdeq_job_id": running}, SESSION) == running
        assert await tool.dependency({"mdeq_job_id": done}, SESSION) is None
        for bad in (failed, theirs):
            with pytest.raises(BackgroundSubmitError) as refused:
                await tool.dependency({"mdeq_job_id": bad}, SESSION)
            assert refused.value.invalid_arguments
        await tool.submit({"mdeq_job_id": done})
        assert tool.transport  # submitted from the MDeq's checkpoint

    async def test_production_needs_the_object_store(self, storage):
        with pytest.raises(BackgroundSubmitError, match="object store"):
            await simulate_tool(FakeMDsmService()).dependency({"checkpoint_ref": "openmm_state_1"}, SESSION)

    async def test_finished_chunks_are_stored_while_running_and_only_the_newest_resume_state_is_kept(self, blob_storage):
        service = FakeMDsmService(blob_storage.blobs)
        tool = simulate_tool(service)
        job = {"id": "job-12345678", "upstream_job_id": "sm-1", "arguments": {}, "result": None}
        first = {"index": 0, "name": "chunk_000", "end_step": 2500000, "end_time_ps": 10000.0, "frames": 1000}
        second = {"index": 1, "name": "chunk_001", "end_step": 5000000, "end_time_ps": 20000.0, "frames": 1000}

        fields = await tool.collect_partial(job, blob_storage, JobPoll("running", progress={"chunks": [first],
                                                                                              "chunk_count": 10}))
        job["result"] = fields
        again = await tool.collect_partial(job, blob_storage, JobPoll("running", progress={"chunks": [first]}))
        fields2 = await tool.collect_partial(job, blob_storage, JobPoll("running", progress={"chunks": [first, second],
                                                                                               "chunk_count": 10}))

        assert again is None
        assert service.uploads == [["topology"], ["chunk_000", "chunk_000_log", "chunk_000_state"],
                                   ["chunk_001", "chunk_001_log", "chunk_001_state"]]
        assert set(fields2["chunk_refs"]) == {"chunk_000", "chunk_001"} and fields2["chunks_stored"] == 2
        assert fields2["resume"]["name"] == "chunk_001" and fields2["resume"]["end_step"] == 5000000
        with pytest.raises(Exception):
            await blob_storage.retrieve(fields["resume"]["state_ref"])  # the older resume state is gone
        _, meta = await blob_storage.retrieve_with_metadata(fields2["chunk_refs"]["chunk_001"])
        assert meta["topology_ref"] == fields2["recorded_topology_ref"] and meta["chunk"] == 1

    async def test_a_lost_job_resumes_after_its_last_stored_chunk(self, blob_storage):
        service = FakeMDsmService()
        _, checkpoint_ref = await equilibrated(blob_storage)
        tool = simulate_tool(service)
        state_ref = await blob_storage.store("openmm_state", b"<State at 20 ns/>")
        chunk_ref = await blob_storage.store("xtc", b"XTC")
        job = {"id": "job-1", "upstream_job_id": "sm-0", "arguments": {"checkpoint_ref": checkpoint_ref},
               "result": {"chunk_refs": {"chunk_000": chunk_ref},
                          "resume": {"chunk_index": 1, "name": "chunk_001", "state_ref": state_ref,
                                     "end_step": 5000000, "end_time_ps": 20000.0}}}

        submitted = await tool.resume(job, blob_storage)
        fresh = await tool.resume({**job, "result": {}}, blob_storage)

        resumed, restarted = service.posted
        assert resumed["state_xml"] == "<State at 20 ns/>"
        assert resumed["resume_from"]["start_chunk"] == 2 and resumed["resume_from"]["start_step"] == 5000000
        assert resumed["resume_from"]["earlier_chunks"]["chunk_000"].startswith("memory-presigned-get://")
        assert "20 ns" in submitted.message
        assert restarted["state_xml"] == "<State/>" and "resume_from" not in restarted
        assert fresh.upstream_id == "sm-2"

    async def test_the_finished_run_stores_its_playback_copy_and_frees_the_service(self, blob_storage):
        service = FakeMDsmService()
        tool = simulate_tool(service)
        chunk = {"index": 0, "name": "chunk_000", "end_step": 25000, "end_time_ps": 100.0, "frames": 10}
        job = {"id": "job-12345678", "upstream_job_id": "sm-1", "arguments": {}, "result": None}
        poll = JobPoll("completed", progress={"chunks": [chunk], "chunk_count": 1}, details={
            "seed": 9, "result": {"atoms": 11901, "trajectory_atoms": 11901, "frames": 10, "viewing_frames": 10,
                                  "viewing_stride": 1, "platform": "CUDA", "device": "RTX"}})

        result = await tool.collect(job, blob_storage, poll)

        assert result["trajectory_format"] == "xtc" and result["viewing_stride"] == 1
        assert result["trajectory_ref"].startswith("xtc_") and result["topology_ref"].startswith("pdb_")
        assert result["checkpoint_ref"].startswith("openmm_state_") and set(result["chunk_refs"]) == {"chunk_000"}
        assert "state_ref" not in result["resume"]
        assert service.uploads[-1] == ["checkpoint", "viewing", "viewing_topology"]
        assert service.deleted == ["/jobs/sm-1"]


BENZENE_SDF = "benzene\n  RDKit          3D\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n$$$$\n"
DOCKED = UBQ.decode().replace("END\n", "HETATM    2  C1  UNL Z   1      10.000  10.000  10.000  1.00  0.00           C\nEND\n")


@pytest.mark.asyncio
class TestLigands:
    async def test_posed_and_crystal_ligands_reach_the_md_service(self, service, storage, monkeypatch):
        from api.tools import rcsb

        async def fake_ccd(code):
            assert code == "BNZ"
            return "c1ccccc1"

        monkeypatch.setattr(rcsb, "ccd_smiles", fake_ccd)
        ref = await storage.store("pdb", UBQ)
        pose = await storage.store("sdf", BENZENE_SDF.encode())
        await tool_for(service).submit({
            "structure_ref": ref, "ligand_refs": [pose], "charge_method": "am1bcc",
            "crystal_ligands": [{"resname": "BNZ", "chain": "A", "resnum": 201}],
        })
        [body] = service.posted
        assert body["ligands"] == [{"sdf": BENZENE_SDF, "name": pose},
                                   {"resname": "BNZ", "chain": "A", "resnum": 201, "template": "c1ccccc1"}]
        assert body["parameters"]["prep"]["ligand"]["charge_method"] == "am1bcc"

    async def test_a_crystal_template_comes_from_a_reference(self, service, storage):
        ref = await storage.store("pdb", UBQ)
        template = await storage.store("sdf", BENZENE_SDF.encode())
        await tool_for(service).submit({
            "structure_ref": ref, "crystal_ligands": [{"resname": "LIG", "template_ref": template}],
        })
        [body] = service.posted
        assert body["ligands"] == [{"resname": "LIG", "template": BENZENE_SDF}]

    async def test_a_typed_smiles_is_refused_with_the_way_out(self, service, storage):
        # A SMILES the model wrote for a crystal ligand is how a saturated reading of a PDB reached an MD run.
        ref = await storage.store("pdb", UBQ)
        with pytest.raises(BackgroundSubmitError, match="prepare_crystal_ligand") as refused:
            await tool_for(service).submit({
                "structure_ref": ref, "crystal_ligands": [{"resname": "LIG", "smiles": "CC1CCCCC1"}],
            })
        assert refused.value.invalid_arguments and service.posted == []

    async def test_a_ligand_without_a_ccd_entry_points_at_prepare_crystal_ligand(self, service, storage, monkeypatch):
        from api.tools import rcsb

        async def no_entry(code):
            raise rcsb.RcsbSearchError(f"No chemical component '{code}'")

        monkeypatch.setattr(rcsb, "ccd_smiles", no_entry)
        ref = await storage.store("pdb", UBQ)
        with pytest.raises(BackgroundSubmitError, match="prepare_crystal_ligand"):
            await tool_for(service).submit({"structure_ref": ref, "crystal_ligands": [{"resname": "LIG"}]})

    async def test_the_wrong_ligand_inputs_are_refused_with_the_way_out(self, service, storage):
        complex_ref = await storage.store("pdb", DOCKED.encode())
        ref = await storage.store("pdb", UBQ)
        pose = await storage.store("sdf", BENZENE_SDF.encode())
        refusals = [
            ({"structure_ref": complex_ref}, "pose_sdf_ref"),
            ({"structure_ref": ref, "ligand_refs": [pose], "solvent": "implicit"}, "explicit solvent"),
            ({"structure_ref": ref, "ligand_refs": ["pdb_12345678"]}, "sdf references"),
            ({"structure_ref": ref, "charge_method": "gasteiger"}, "nagl"),
        ]
        for arguments, message in refusals:
            with pytest.raises(BackgroundSubmitError, match=message) as refused:
                await tool_for(service).submit(arguments)
            assert refused.value.invalid_arguments
        assert service.posted == []

    async def test_the_ligands_are_stored_and_the_production_run_gets_them(self, service, storage):
        original = service.handler

        def with_ligands(request):
            if request.url.path == "/jobs/up-1/outputs/ligands":
                return httpx.Response(200, content=b"charged ligands")
            response = original(request)
            if request.url.path == "/jobs/up-1":
                body = response.json()
                body["result"]["preparation"]["ligands"] = [{"name": "BNZ", "charge_method": "nagl"}]
                return httpx.Response(200, json=body)
            return response

        tool = MDEquilibrateTool()
        tool.transport = httpx.MockTransport(with_ligands)
        poll = await tool.poll("up-1")
        job = {"id": "job-1", "upstream_job_id": "up-1", "arguments": {"structure_ref": "pdb_abc12345"}}

        result = await tool.collect(job, storage, poll)

        assert await storage.retrieve(result["ligands_ref"]) == b"charged ligands"
        _, checkpoint_meta = await storage.retrieve_with_metadata(result["checkpoint_ref"])
        assert checkpoint_meta["ligands_ref"] == result["ligands_ref"]
        assert result["ligands_ref"] in result["artifact_refs"]

        simulate = MDSimulateTool()
        simulate.transport = httpx.MockTransport(FakeMDsmService().handler)
        simulate.store = InMemoryJobStore()
        body, inputs = await simulate._request({"checkpoint_ref": result["checkpoint_ref"]})
        assert body["ligands_sdf"] == "charged ligands" and inputs["ligands_ref"] == result["ligands_ref"]


@pytest.mark.asyncio
async def test_ccd_smiles_reads_the_chemical_component_dictionary(monkeypatch):
    from api.tools import rcsb

    calls = []

    async def fake_post(url, payload):
        calls.append(payload["variables"]["id"])
        if payload["variables"]["id"] == "STI":
            return 200, {"data": {"chem_comp": {"rcsb_chem_comp_descriptor": {
                "SMILES": "Cc1ccc", "SMILES_stereo": "Cc1ccc(stereo)"}}}}
        return 200, {"data": {"chem_comp": None}}

    monkeypatch.setattr(rcsb, "_post_json", fake_post)
    monkeypatch.setattr(rcsb, "_ccd_smiles_cache", {})
    assert await rcsb.ccd_smiles("sti") == "Cc1ccc(stereo)"
    assert await rcsb.ccd_smiles("STI") == "Cc1ccc(stereo)" and calls == ["STI"]
    with pytest.raises(rcsb.RcsbSearchError, match="No chemical component 'XXX'"):
        await rcsb.ccd_smiles("XXX")


def test_job_status_names_the_ligands_and_how_they_were_charged():
    from api.tools.md import _describe_job

    text = _describe_job({"id": "j1", "job_type": "MDeq", "status": "completed", "progress": {}, "result": {
        "ligands_ref": "sdf_lig", "checkpoint_ref": "openmm_state_1",
        "preparation": {"solvent": "explicit", "atoms": 24761, "waters": 7000, "ions": {"Na+": 20, "Cl-": 28},
                        "box_shape": "dodecahedron", "box_volume_nm3": 240.0, "net_charge": 8.0,
                        "small_molecule_forcefield": "openff-2.3.0",
                        "ligands": [{"name": "BNZ", "resname": "BNZ", "atoms": 12, "formal_charge": 0,
                                     "charge_method": "nagl", "charge_seconds": 0.7, "charges_cached": False}]},
        "convergence": {"passed": True, "checks": [{"name": "ligand_rmsd_nm", "value": 0.08, "limit": 0.3,
                                                    "passed": True}]}}})
    assert "BNZ (BNZ, 12 atoms, formal charge +0, NAGL charges in 0.7 s)" in text
    assert "openff-2.3.0" in text and "mixed pairing" in text and "Net charge before ions: +8" in text
    assert "ligand_rmsd_nm 0.08 ok" in text and "sdf_lig" in text

    running = _describe_job({"id": "j2", "job_type": "MDsm", "status": "running", "result": {},
                             "progress": {"chunks": [{"name": "chunk_000", "ligand_rmsd_nm_max": 0.12,
                                                      "ligand_rmsd_nm_mean": 0.09}]}})
    assert "Ligand RMSD in the pocket: at most 0.12 nm (in chunk_000)" in running


def test_the_tool_version_names_cupotential_only_when_it_ran():
    assert engine_version({"openmm_version": "8.4"}) == "OpenMM 8.4"
    assert engine_version({"openmm_version": "8.4", "engine": "openmm", "cupotential_version": None}) == "OpenMM 8.4"
    assert engine_version({"openmm_version": "8.4", "engine": "cupotential", "cupotential_version": "0.3.5"}) == \
        "OpenMM 8.4 + cuPotential 0.3.5"


def test_mdeq_frames_are_timed_from_the_start_of_the_last_stage():
    from api.tools.md import _mdeq_frame_timing

    resolved = {
        "solvent": {"model": "explicit"},
        "output": {"trajectory_interval_ps": 10.0},
        "equilibration": {"explicit": {"stages": [
            {"name": "heat", "duration_ps": 100}, {"name": "npt_restrained", "duration_ps": 400},
            {"name": "npt_free", "duration_ps": 1000}]}},
    }

    assert _mdeq_frame_timing(resolved) == {"first_frame_ps": 510.0, "frame_interval_ps": 10.0}
    assert _mdeq_frame_timing({}) == {}


def test_mdsm_playback_frames_are_spaced_by_the_viewing_stride():
    from api.tools.md import _mdsm_frame_timing

    resolved = {"production": {"trajectory_interval_ps": 10.0}}

    assert _mdsm_frame_timing(resolved, 20) == {"first_frame_ps": 10.0, "frame_interval_ps": 200.0}
    assert _mdsm_frame_timing(resolved, None) == {"first_frame_ps": 10.0, "frame_interval_ps": 10.0}
    assert _mdsm_frame_timing({}, 5) == {}
