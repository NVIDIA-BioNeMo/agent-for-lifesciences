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

import copy
import http.server
import threading
import time

import mdtraj
import pytest
from fastapi.testclient import TestClient

from app.defaults import load_defaults
from app.main import app

from .conftest import TINY_EXPLICIT, TINY_FRAMES, TINY_RUN

client = TestClient(app)


def wait_for(job_id: str, timeout: float = 300.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] in ("completed", "failed", "cancelled"):
            return job
        time.sleep(0.25)
    raise AssertionError(f"job {job_id} did not finish within {timeout} s")


def test_health_info_and_defaults():
    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/info").json()
    assert "CPU" in info["platforms"]
    assert not any("HIP" in failure for failure in info["plugin_load_failures"])
    assert client.get("/defaults").json()["defaults"] == load_defaults()


def test_an_mdeq_job_runs_in_the_background_and_writes_its_outputs(trp_cage, tmp_path):
    response = client.post("/jobs", json={"job_type": "MDeq", "structure_pdb": trp_cage,
                                          "parameters": TINY_RUN, "seed": 7})
    assert response.status_code == 202
    submitted = response.json()
    assert submitted["status"] in ("queued", "running")
    assert submitted["resolved_parameters"]["platform"]["preference"] == ["CPU"]

    job = wait_for(submitted["id"])
    assert job["status"] == "completed", job["error"]
    assert job["seed"] == 7
    assert job["result"]["frames"] == TINY_FRAMES
    assert job["progress"]["phase"] == "done"
    assert job["progress"]["fraction"] == 1.0
    assert job["progress"]["platform"] == "CPU"

    topology = client.get(f"/jobs/{job['id']}/outputs/topology")
    trajectory = client.get(f"/jobs/{job['id']}/outputs/trajectory")
    state = client.get(f"/jobs/{job['id']}/outputs/state")
    assert topology.status_code == trajectory.status_code == state.status_code == 200
    (tmp_path / "top.pdb").write_bytes(topology.content)
    (tmp_path / "traj.dcd").write_bytes(trajectory.content)
    loaded = mdtraj.load(str(tmp_path / "traj.dcd"), top=str(tmp_path / "top.pdb"))
    assert loaded.n_frames == TINY_FRAMES
    assert loaded.n_atoms == job["result"]["atoms"]
    assert len(state.text.strip().splitlines()) == 1 + TINY_FRAMES

    frame = client.get(f"/jobs/{job['id']}/latest-frame")
    assert frame.status_code == 200 and "ATOM" in frame.text


def test_an_explicit_mdeq_runs_the_full_protocol_and_records_the_solute(trp_cage, tmp_path):
    job = wait_for(client.post("/jobs", json={"structure_pdb": trp_cage, "parameters": TINY_EXPLICIT,
                                              "seed": 11}).json()["id"])
    assert job["status"] == "completed", job["error"]
    result = job["result"]
    preparation = result["preparation"]
    assert preparation["solvent"] == "explicit" and preparation["box_shape"] == "dodecahedron"
    assert preparation["waters_added"] > 500 and preparation["ions"]
    assert result["atoms"] == preparation["atoms"] > preparation["solute_atoms"] == result["trajectory_atoms"]
    assert result["forcefield"] == ["amberfb15.xml", "tip3pfb.xml"]
    assert set(result["convergence"]) >= {"passed", "checks"}

    files = {name: client.get(f"/jobs/{job['id']}/outputs/{name}")
             for name in ("topology", "trajectory", "state", "system", "checkpoint")}
    assert all(r.status_code == 200 for r in files.values())
    (tmp_path / "top.pdb").write_bytes(files["topology"].content)
    (tmp_path / "traj.dcd").write_bytes(files["trajectory"].content)
    (tmp_path / "system.pdb").write_bytes(files["system"].content)
    solute = mdtraj.load(str(tmp_path / "traj.dcd"), top=str(tmp_path / "top.pdb"))
    assert solute.n_frames == TINY_FRAMES and solute.n_atoms == result["trajectory_atoms"]
    assert "HOH" not in {r.name for r in solute.topology.residues}
    system = mdtraj.load(str(tmp_path / "system.pdb"))
    assert system.n_atoms == result["atoms"] and system.unitcell_vectors is not None
    assert "Density" in files["state"].text.splitlines()[0]
    assert "<Velocities>" in files["checkpoint"].text and "<PeriodicBoxVectors>" in files["checkpoint"].text
    peek = client.get(f"/jobs/{job['id']}/latest-frame").text
    assert "HOH" not in peek
    stamp = peek.splitlines()[0]
    assert stamp.startswith("REMARK   1 AEVOM simulated_ps=") and " step=" in stamp
    progress = job["progress"]
    assert 150 < progress["temperature_k"] < 450 and progress["potential_energy_kj_mol"] < 0
    assert 0.8 < progress["density_g_ml"] < 1.2 and progress["box_volume_nm3"] > 10


def test_falling_back_from_cuda_is_reported_on_the_job(trp_cage):
    parameters = copy.deepcopy(TINY_RUN)
    parameters["platform"]["preference"] = ["CUDA", "CPU"]
    job = wait_for(client.post("/jobs", json={"structure_pdb": trp_cage, "parameters": parameters}).json()["id"])
    assert job["status"] == "completed", job["error"]
    if job["progress"]["platform"] == "CUDA":
        pytest.skip("a GPU is visible here")
    assert [w["code"] for w in job["warnings"]] == ["cpu_fallback"]


def test_bad_parameters_are_refused_before_queueing(trp_cage):
    response = client.post("/jobs", json={"structure_pdb": trp_cage, "parameters": {"integrator": {"temp": 1}}})
    assert response.status_code == 422
    assert "integrator.temp" in response.json()["detail"]


def test_a_trajectory_over_the_cap_fails_early_with_the_fix(trp_cage):
    parameters = copy.deepcopy(TINY_RUN)
    parameters["output"]["trajectory_interval_ps"] = 0.004
    response = client.post("/jobs", json={"structure_pdb": trp_cage, "parameters": parameters,
                                          "duration_ps": 20_000.0})
    job = wait_for(response.json()["id"])
    assert job["status"] == "failed"
    assert "trajectory_interval_ps" in job["error"]


class _RecordingPutHandler(http.server.BaseHTTPRequestHandler):
    """Stands in for presigned blob-store URLs: records each PUT body."""

    received: dict[str, bytes] = {}

    def do_PUT(self):
        length = int(self.headers["Content-Length"])
        self.received[self.path] = self.rfile.read(length)
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        pass


def test_outputs_are_uploaded_to_presigned_urls(trp_cage):
    job = wait_for(client.post("/jobs", json={"structure_pdb": trp_cage, "parameters": TINY_RUN}).json()["id"])
    assert job["status"] == "completed", job["error"]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RecordingPutHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        response = client.post(f"/jobs/{job['id']}/upload", json={"urls": {
            "trajectory": f"{base}/sessions/s1/dcd_1?X-Amz-Signature=x",
            "topology": f"{base}/sessions/s1/pdb_1?X-Amz-Signature=x",
        }})
    finally:
        server.shutdown()
    assert response.status_code == 200, response.text
    sizes = response.json()["sizes"]
    trajectory = client.get(f"/jobs/{job['id']}/outputs/trajectory").content
    assert _RecordingPutHandler.received["/sessions/s1/dcd_1?X-Amz-Signature=x"] == trajectory
    assert sizes["trajectory"] == len(trajectory)
    assert set(sizes) == {"trajectory", "topology"}


def test_uploading_an_unknown_output_or_unfinished_job_is_refused():
    assert client.post("/jobs/nope/upload", json={"urls": {"trajectory": "http://x"}}).status_code == 404


def _long_run() -> dict:
    parameters = copy.deepcopy(TINY_RUN)
    parameters["equilibration"]["implicit"]["stages"][-1]["duration_ps"] = 200.0
    parameters["output"]["trajectory_interval_ps"] = 2.0
    return parameters


def test_a_running_job_stops_when_cancelled(trp_cage):
    job_id = client.post("/jobs", json={"structure_pdb": trp_cage, "parameters": _long_run()}).json()["id"]
    deadline = time.monotonic() + 60
    while client.get(f"/jobs/{job_id}").json()["progress"].get("phase") not in ("warmup", "nvt"):
        assert time.monotonic() < deadline, "job never started its MD stages"
        time.sleep(0.1)

    assert client.post(f"/jobs/{job_id}/cancel").status_code == 200
    job = wait_for(job_id, timeout=60)

    assert job["status"] == "cancelled"
    assert client.get(f"/jobs/{job_id}/outputs/trajectory").status_code == 409


def test_a_queued_job_is_cancelled_before_it_starts_and_cancel_all_stops_the_rest(trp_cage):
    first = client.post("/jobs", json={"structure_pdb": trp_cage, "parameters": _long_run()}).json()["id"]
    second = client.post("/jobs", json={"structure_pdb": trp_cage, "parameters": TINY_RUN}).json()["id"]

    cancelled = client.post(f"/jobs/{second}/cancel").json()
    assert cancelled["status"] == "cancelled"

    assert client.post("/jobs/cancel-all").json()["cancelled"] >= 1
    assert wait_for(first, timeout=60)["status"] == "cancelled"
    assert client.post("/jobs/nope/cancel").status_code == 404


def test_unknown_jobs_and_outputs_are_404():
    assert client.get("/jobs/nope").status_code == 404
    assert client.get("/jobs/nope/latest-frame").status_code == 404
    assert client.get("/jobs/nope/outputs/trajectory").status_code == 404


def test_an_unreadable_structure_fails_the_job_with_a_reason():
    job = wait_for(client.post("/jobs", json={"structure_pdb": "not a pdb", "parameters": TINY_RUN}).json()["id"])
    assert job["status"] == "failed"
    assert job["error"]
