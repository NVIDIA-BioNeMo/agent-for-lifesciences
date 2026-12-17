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

"""The Task strip's routes serve one session's background jobs and nothing else."""

import asyncio
import json

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from api.auth.deps import get_scoped_storage, require_owned_session
from api.jobs import routes
from api.jobs.store import InMemoryJobStore
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import DataStorageService

SESSION, OTHER = "sess_mine", "sess_theirs"


class FrameTool:
    async def latest_frame(self, upstream_id):
        return "ATOM latest" if upstream_id == "up-1" else None


@pytest.fixture
def world(monkeypatch):
    store = InMemoryJobStore()
    service = DataStorageService(repository=InMemoryDataArtifactRepository())
    monkeypatch.setattr(routes, "_store", store)
    monkeypatch.setattr(routes, "_registry", {"md_equilibrate": FrameTool()})

    app = FastAPI()
    app.include_router(routes.router)

    def owned(request: Request) -> str:
        return request.query_params["session_id"]

    def scoped(request: Request) -> SessionScopedStorage:
        return SessionScopedStorage(service, owned(request))

    app.dependency_overrides[require_owned_session] = owned
    app.dependency_overrides[get_scoped_storage] = scoped
    return TestClient(app), store, service


def run(coro):
    return asyncio.run(coro)


async def make_job(store, service, session_id, status="completed"):
    storage = SessionScopedStorage(service, session_id)
    top = await storage.store("pdb", b"ATOM topology")
    traj = await storage.store("dcd", b"CORD frames")
    row = await store.create(tool_name="md_equilibrate", arguments={}, session_id=session_id, request_id=None,
                             job_type="MDeq", upstream_job_id="up-1", progress={"fraction": 1.0})
    await store.update(row["id"], status=status, result={"topology_ref": top, "trajectory_ref": traj})
    return row["id"]


def test_the_list_shows_only_this_sessions_background_jobs(world):
    client, store, service = world
    mine = run(make_job(store, service, SESSION))
    run(make_job(store, service, OTHER))

    jobs = client.get("/api/jobs", params={"session_id": SESSION}).json()["jobs"]

    assert [j["id"] for j in jobs] == [mine]
    assert jobs[0]["job_type"] == "MDeq" and jobs[0]["status"] == "completed"
    assert "arguments" not in jobs[0]


def test_files_are_the_jobs_own_outputs_as_raw_bytes(world):
    client, store, service = world
    job_id = run(make_job(store, service, SESSION))

    trajectory = client.get(f"/api/jobs/{job_id}/files/trajectory", params={"session_id": SESSION})
    topology = client.get(f"/api/jobs/{job_id}/files/topology", params={"session_id": SESSION})

    assert trajectory.status_code == 200 and trajectory.content == b"CORD frames"
    assert topology.content == b"ATOM topology"
    assert client.get(f"/api/jobs/{job_id}/files/state", params={"session_id": SESSION}).status_code == 404


def test_files_stream_in_ranges(world):
    client, store, service = world
    job_id = run(make_job(store, service, SESSION))

    response = client.get(
        f"/api/jobs/{job_id}/files/trajectory", params={"session_id": SESSION}, headers={"Range": "bytes=0-3"}
    )

    assert response.status_code == 206
    assert response.content == b"CORD"
    assert response.headers["content-range"] == "bytes 0-3/11"


def test_another_sessions_job_is_a_404_everywhere(world):
    client, store, service = world
    theirs = run(make_job(store, service, OTHER))

    for path in (f"/api/jobs/{theirs}/files/trajectory", f"/api/jobs/{theirs}/latest-frame"):
        assert client.get(path, params={"session_id": SESSION}).status_code == 404
    assert client.post(f"/api/jobs/{theirs}/cancel", params={"session_id": SESSION}).status_code == 404


def test_cancel_marks_a_running_job_cancelled_and_leaves_a_finished_one(world):
    client, store, service = world
    running = run(make_job(store, service, SESSION, status="running"))
    finished = run(make_job(store, service, SESSION))

    response = client.post(f"/api/jobs/{running}/cancel", params={"session_id": SESSION})

    assert response.status_code == 200 and response.json()["status"] == "cancelled"
    assert client.post(f"/api/jobs/{finished}/cancel", params={"session_id": SESSION}).json()["status"] == "completed"


def test_files_wait_for_the_job_to_finish(world):
    client, store, service = world
    job_id = run(make_job(store, service, SESSION, status="running"))

    assert client.get(f"/api/jobs/{job_id}/files/trajectory", params={"session_id": SESSION}).status_code == 409


def test_the_latest_frame_comes_from_the_jobs_service(world):
    client, store, service = world
    job_id = run(make_job(store, service, SESSION, status="running"))

    response = client.get(f"/api/jobs/{job_id}/latest-frame", params={"session_id": SESSION})

    assert response.status_code == 200 and response.text == "ATOM latest"


def test_the_stream_pushes_the_task_list_and_then_its_changes(world, monkeypatch):
    client, store, service = world
    monkeypatch.setattr(routes, "STREAM_POLL_S", 0.01)
    job_id = run(make_job(store, service, SESSION, status="running"))
    run(make_job(store, service, OTHER))

    events = []
    with client.stream("GET", "/api/jobs/stream", params={"session_id": SESSION}) as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            events.append(json.loads(line[len("data: "):])["jobs"])
            if len(events) == 1:
                run(store.update(job_id, status="completed"))
            else:
                break

    assert [[j["id"] for j in jobs] for jobs in events] == [[job_id], [job_id]]
    assert [jobs[0]["status"] for jobs in events] == ["running", "completed"]


SAMPLE_LIGAND_SDF = (
    "MOL\n  RDKit 3D\n\n"
    "  1  0  0  0  0  0  0  0  0  0999 V2000\n"
    "    1.0000    2.0000    3.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
    "M  END\n"
)


async def make_docklib_job(store, service, session_id):
    storage = SessionScopedStorage(service, session_id)
    rec_ref = await storage.store("pdb", b"ATOM      1  CA  ALA A   1      10.000   0.000   0.000  1.00 20.00           C\nEND\n")
    shard_ref = await storage.store(
        "json",
        json.dumps({
            "chunk_index": 0,
            "results": [
                {
                    "compound": "DEL_001",
                    "smiles": "CCO",
                    "affinity_kcal_mol": -9.8,
                    "poses": [{"rank": 1, "affinity": -9.8, "sdf": SAMPLE_LIGAND_SDF, "rotatable_bonds": 2}],
                },
                {
                    "compound": "DEL_002",
                    "smiles": "CCC",
                    "affinity_kcal_mol": -8.1,
                    "poses": [{"rank": 1, "affinity": -8.1, "sdf": SAMPLE_LIGAND_SDF, "rotatable_bonds": 1}],
                },
            ],
            "errors": [],
        }).encode("utf-8"),
        metadata={"source": "dock_library_shard", "ephemeral": True},
    )
    row = await store.create(
        tool_name="dock_library",
        arguments={},
        session_id=session_id,
        request_id=None,
        job_type="DockLib",
        upstream_job_id="json_manifest",
        progress={"phase": "chunk 1/2", "fraction": 0.475, "receptor_ref": rec_ref, "center": [10.0, 0.0, 0.0], "box_size": 22.0},
    )
    await store.update(
        row["id"],
        status="running",
        result={
            "receptor_ref": rec_ref,
            "center": [10.0, 0.0, 0.0],
            "box_size": 22.0,
            "completed_chunks": {
                "0": {
                    "index": 0,
                    "shard_ref": shard_ref,
                    "best_affinity": -9.8,
                    "best_compound": "DEL_001",
                    "preview_compounds": ["DEL_001", "DEL_002"],
                    "preview_start": 0,
                    "preview_count": 2,
                }
            },
        },
    )
    return row["id"], rec_ref


def test_dock_preview_and_save_pose_routes_enforce_session_ownership(world):
    client, store, service = world
    mine_id, rec_ref = run(make_docklib_job(store, service, SESSION))
    theirs_id, _ = run(make_docklib_job(store, service, OTHER))
    md_id = run(make_job(store, service, SESSION, status="running"))

    # Session isolation & non-DockLib job checks
    assert client.get(f"/api/jobs/{theirs_id}/dock-preview", params={"session_id": SESSION}).status_code == 404
    assert client.post(f"/api/jobs/{theirs_id}/save-pose", params={"session_id": SESSION}, json={"compound": "DEL_001"}).status_code == 404
    assert client.get(f"/api/jobs/{md_id}/dock-preview", params={"session_id": SESSION}).status_code == 404
    assert client.post(f"/api/jobs/{md_id}/save-pose", params={"session_id": SESSION}, json={"compound": "DEL_001"}).status_code == 404

    # Live preview returns receptor + sampled frames
    resp = client.get(
        f"/api/jobs/{mine_id}/dock-preview",
        params={"session_id": SESSION, "include_receptor": "true", "after": -1},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["receptor_ref"] == rec_ref
    assert "ATOM" in body["receptor_pdb"]
    assert [f["compound"] for f in body["frames"]] == ["DEL_001", "DEL_002"]
    assert body["cursor"] == 1

    # Save pose persists a permanent non-ephemeral SDF artifact
    save_resp = client.post(
        f"/api/jobs/{mine_id}/save-pose",
        params={"session_id": SESSION},
        json={"compound": "DEL_001", "chunk_index": 0},
    )
    assert save_resp.status_code == 200
    saved = save_resp.json()
    assert saved["reference"].startswith("sdf_")
    assert saved["compound"] == "DEL_001"
    storage = SessionScopedStorage(service, SESSION)
    content = run(storage.retrieve(saved["reference"])).decode("utf-8")
    assert content.splitlines()[0] == "DEL_001"


def test_job_status_show_mode_supports_docklib():
    from api.tools.md import _show_mode

    mode_live, msg_live = _show_mode({"job_type": "DockLib", "status": "running"}, "live")
    assert mode_live == "live"
    assert "live" in msg_live.lower()

    mode_done, msg_done = _show_mode({"job_type": "DockLib", "status": "completed"}, "play")
    assert mode_done == "play"
    assert "ranked" in msg_done.lower()

    mode_done_live, _ = _show_mode({"job_type": "DockLib", "status": "completed"}, "live")
    assert mode_done_live == "play"
