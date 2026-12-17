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

"""MDsm: chunks, checkpoints, both kinds of resume, the CPU policy and the viewing copy."""

import copy
import http.server
import json
import threading
import time
from functools import partial
from pathlib import Path

import mdtraj
import pytest
from pydantic import ValidationError

from app import production
from app.defaults import resolve, resolve_production
from app.jobs import COMPLETED, FAILED, JOB_FILE, JobQueue
from app.production import chunk_files, viewing_stride, xtc_steps
from app.runner import OUTPUT_FILES, run_mdeq

from .conftest import TINY_EXPLICIT

# 6 ps in three 2 ps chunks, a checkpoint every 1 ps, a frame every 0.1 ps:
# 1,500 steps, 20 frames per chunk.
TINY_PRODUCTION = {
    "platform": {"preference": ["CPU"]},
    "production": {"duration_ns": 0.006, "chunk_ns": 0.002, "checkpoint_interval_ns": 0.001,
                   "trajectory_interval_ps": 0.1, "state_data_interval_ps": 0.1, "peek_frame_interval_ps": 0.5},
}
CHUNK_STEPS, FRAME_STEPS = 500, 25


@pytest.fixture(scope="module")
def equilibrated(tmp_path_factory, trp_cage_module):
    """A tiny explicit MDeq's system and final state, the inputs of every MDsm here."""
    workdir = tmp_path_factory.mktemp("mdeq")
    run_mdeq(trp_cage_module, resolve(TINY_EXPLICIT), 3, workdir, lambda p: None, lambda w: None)
    return (workdir / OUTPUT_FILES["system"]).read_text(), (workdir / OUTPUT_FILES["checkpoint"]).read_text()


@pytest.fixture(scope="module")
def trp_cage_module():
    return (Path(__file__).parent / "1l2y_model1.pdb").read_text()


def wait(queue: JobQueue, job_id: str, timeout: float = 300.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = queue.get(job_id)
        if job.status in ("completed", "failed", "cancelled"):
            return job
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} did not finish")


def all_steps(job) -> list[int]:
    steps = []
    for chunk in sorted(job.chunks, key=lambda c: c["index"]):
        steps += xtc_steps(job.output_path(chunk["name"]))
    return steps


def submit(queue, equilibrated, overrides=TINY_PRODUCTION, **kwargs):
    system_pdb, state_xml = equilibrated
    return queue.submit("MDsm", system_pdb, resolve_production(copy.deepcopy(overrides)), 5,
                        state_xml=kwargs.pop("state_xml", state_xml), **kwargs)


def test_production_defaults_and_their_rules():
    params = resolve_production()
    assert params.production.duration_ns == 100.0 and params.production.trajectory_interval_ps == 10.0
    assert params.production.trajectory_atoms == "all" and params.production.chunk_ns == 10.0
    shortcut = resolve_production(duration_ns=20.0, trajectory_interval_ps=5.0).production
    assert (shortcut.duration_ns, shortcut.trajectory_interval_ps) == (20.0, 5.0)
    with pytest.raises(ValidationError, match="multiple of checkpoint_interval_ns"):
        resolve_production({"production": {"checkpoint_interval_ns": 3.0}})
    with pytest.raises(ValidationError, match="whole number of trajectory_interval_ps"):
        resolve_production({"production": {"trajectory_interval_ps": 3.0}})
    with pytest.raises(ValueError, match="NPT needs explicit solvent"):
        resolve_production({"solvent": {"model": "implicit"}})


def test_the_viewing_stride_keeps_both_browser_limits():
    assert viewing_stride(10_000, 1231, 5000, 250) == 2
    assert viewing_stride(100_000, 1231, 5000, 250) == 20
    assert viewing_stride(500, 24_000, 5000, 250) == 1
    assert viewing_stride(1_000, 24_000, 5000, 250) == 2  # 1,000 x 24k atoms x 12 B is 275 MiB
    assert viewing_stride(5_000, 24_000, 5000, 250) == 6
    assert viewing_stride(10, 100, 5000, 250) == 1


def test_a_production_run_writes_chunks_that_join_up(equilibrated, tmp_path):
    queue = JobQueue(tmp_path)
    job = wait(queue, submit(queue, equilibrated).id)
    assert job.status == COMPLETED, job.error

    assert [c["name"] for c in job.chunks] == ["chunk_000", "chunk_001", "chunk_002"]
    assert all(c["frames"] == 20 for c in job.chunks)
    assert all_steps(job) == list(range(FRAME_STEPS, 3 * CHUNK_STEPS + 1, FRAME_STEPS))
    result = job.result
    assert result["trajectory_atoms"] == result["atoms"] > 3000 and result["frames"] == 60
    assert result["viewing_atoms"] == 304 and result["viewing_frames"] == 60 and result["viewing_stride"] == 1
    viewing = mdtraj.load(str(job.output_path("viewing")), top=str(job.output_path("viewing_topology")))
    assert viewing.n_atoms == 304 and viewing.n_frames == 60
    assert "Density" in job.output_path("chunk_000_log").read_text().splitlines()[0]
    assert "<Velocities>" in job.output_path("chunk_002_state").read_text()
    assert job.progress["temperature_k"] > 0 and "density_g_ml" in job.progress
    stamp = (job.workdir / "latest.pdb").read_text().splitlines()[0]
    assert stamp == f"REMARK   1 AEVOM simulated_ps={3 * CHUNK_STEPS * 0.004:.3f} step={3 * CHUNK_STEPS}"


def test_the_trajectory_can_record_the_protein_alone(equilibrated, tmp_path):
    queue = JobQueue(tmp_path)
    overrides = copy.deepcopy(TINY_PRODUCTION)
    overrides["production"]["trajectory_atoms"] = "solute"
    job = wait(queue, submit(queue, equilibrated, overrides).id)
    assert job.status == COMPLETED, job.error
    chunk = mdtraj.load(str(job.output_path("chunk_000")), top=str(job.output_path("topology")))
    assert chunk.n_atoms == 304 == job.result["trajectory_atoms"]


def test_a_process_restart_resumes_from_the_last_local_checkpoint(equilibrated, tmp_path):
    first = JobQueue(tmp_path)
    job = submit(first, equilibrated)
    deadline = time.monotonic() + 120
    while first.get(job.id).checkpoint.get("step", 0) < CHUNK_STEPS + 250:  # one checkpoint into chunk_001
        assert time.monotonic() < deadline
        time.sleep(0.02)
    first.cancel(job.id)
    stopped = wait(first, job.id)
    written = xtc_steps(stopped.output_path("chunk_001"))
    # As if the process had died there: the record still says running.
    record = json.loads((stopped.workdir / JOB_FILE).read_text())
    record["status"] = "running"
    (stopped.workdir / JOB_FILE).write_text(json.dumps(record))

    second = JobQueue(tmp_path)
    resumed = wait(second, job.id)

    assert resumed.status == COMPLETED, resumed.error
    assert resumed.resumed == 1 and "resumed" in [w["code"] for w in resumed.warnings]
    assert [c["name"] for c in resumed.chunks] == ["chunk_000", "chunk_001", "chunk_002"]
    assert all_steps(resumed) == list(range(FRAME_STEPS, 3 * CHUNK_STEPS + 1, FRAME_STEPS))
    assert max(written) >= record["checkpoint"]["step"]  # frames past the checkpoint were dropped and redone


class _Files(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def test_a_resubmission_continues_after_a_stored_chunk_and_fetches_the_earlier_ones(equilibrated, tmp_path):
    original = JobQueue(tmp_path / "original")
    done = wait(original, submit(original, equilibrated).id)
    assert done.status == COMPLETED, done.error
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(_Files, directory=str(done.workdir)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/{chunk_files(0)['chunk_000']}"
        queue = JobQueue(tmp_path / "elsewhere")
        job = wait(queue, submit(
            queue, equilibrated, state_xml=done.output_path("chunk_000_state").read_text(),
            resume_from={"start_chunk": 1, "start_step": CHUNK_STEPS, "earlier_chunks": {"chunk_000": url}},
        ).id)
    finally:
        server.shutdown()

    assert job.status == COMPLETED, job.error
    assert [c["name"] for c in job.chunks] == ["chunk_001", "chunk_002"]
    assert all_steps(job) == list(range(CHUNK_STEPS + FRAME_STEPS, 3 * CHUNK_STEPS + 1, FRAME_STEPS))
    assert job.result["viewing_frames"] == 60  # the fetched chunk is in the playback copy


def test_a_long_cpu_run_is_refused_with_its_measured_eta(equilibrated, tmp_path, monkeypatch):
    monkeypatch.setattr(production, "CPU_BENCHMARK_S", 0.0)
    overrides = copy.deepcopy(TINY_PRODUCTION)
    overrides["platform"]["cpu_long_run_threshold_hours"] = 1e-7
    queue = JobQueue(tmp_path)

    refused = wait(queue, submit(queue, equilibrated, overrides).id)
    allowed = wait(queue, submit(queue, equilibrated, overrides, allow_cpu_long_run=True).id)

    assert refused.status == FAILED and "cpu_long_run" in refused.error and "ns/day" in refused.error
    assert "allow_cpu_long_run=true" in refused.error
    assert allowed.status == COMPLETED, allowed.error


def test_a_trajectory_over_the_storage_limit_fails_early_with_the_fix(equilibrated, tmp_path):
    queue = JobQueue(tmp_path)
    job = wait(queue, submit(queue, equilibrated, max_trajectory_bytes=1000).id)
    assert job.status == FAILED and "trajectory_interval_ps" in job.error and not job.chunks


def test_finished_chunks_are_served_while_running_and_a_finished_job_can_be_deleted(equilibrated, tmp_path):
    queue = JobQueue(tmp_path)
    job = submit(queue, equilibrated)
    assert not job.output_ready("chunk_000")
    done = wait(queue, job.id)
    assert done.output_ready("chunk_000") and done.output_ready("viewing")
    assert queue.delete(job.id) is True
    assert queue.get(job.id) is None and not done.workdir.exists()
    assert queue.delete("nope") is None
