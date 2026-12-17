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

"""cuPotential on a GPU: its forces against stock OpenMM's, and the service's runs on it.

Needs the md-gpu image and a CUDA device (make test-md-gpu); skipped anywhere else.
"""

import copy
from pathlib import Path

import numpy as np
import openmm
import pytest
from openmm import unit

from app import engine as engines
from app import production
from app.defaults import resolve, resolve_production
from app.jobs import JobQueue
from app.platform import platform_properties
from app.prep import prepare
from app.production import xtc_steps
from app.runner import OUTPUT_FILES, run_mdeq

from .conftest import TINY_EXPLICIT
from .test_production import CHUNK_STEPS, FRAME_STEPS, TINY_PRODUCTION, wait


def _cuda_usable() -> bool:
    system = openmm.System()
    system.addParticle(1.0)
    try:
        openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("CUDA"),
                       platform_properties("CUDA", "mixed"))
    except Exception:
        return False
    return True


pytestmark = pytest.mark.skipif(not (engines.available()["available"] and _cuda_usable()),
                                reason="needs the cuPotential plugin and a CUDA device (the md-gpu image)")

ON_CUDA = {"platform": {"preference": ["CUDA"]}}


def _with(base, extra):
    merged = copy.deepcopy(base)
    for key, value in extra.items():
        merged[key] = {**merged.get(key, {}), **value}
    return merged


def _energy_forces(system, positions, box):
    context = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("CUDA"),
                             platform_properties("CUDA", "mixed"))
    context.setPeriodicBoxVectors(*box)
    context.setPositions(positions)
    state = context.getState(getEnergy=True, getForces=True)
    return (state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))


def test_cupotential_forces_match_stock_openmm_in_a_dodecahedron(trp_cage):
    prepared = prepare(trp_cage, resolve(), seed=1)
    box = prepared.topology.getPeriodicBoxVectors()
    context = openmm.Context(prepared.system, openmm.VerletIntegrator(0.001),
                             openmm.Platform.getPlatformByName("CUDA"), platform_properties("CUDA", "mixed"))
    context.setPeriodicBoxVectors(*box)
    context.setPositions(prepared.positions)
    openmm.LocalEnergyMinimizer.minimize(context, 10.0, 500)
    positions = context.getState(getPositions=True).getPositions()
    del context

    stock_energy, stock_forces = _energy_forces(prepared.system, positions, box)
    energy, forces = _energy_forces(engines.convert(prepared.system), positions, box)
    assert abs(energy - stock_energy) / abs(stock_energy) < 1e-4
    assert np.sqrt(np.mean((forces - stock_forces) ** 2)) / np.sqrt(np.mean(stock_forces ** 2)) < 2e-3


def test_the_converted_system_keeps_everything_but_the_three_swapped_forces(trp_cage):
    stock = prepare(trp_cage, resolve(), seed=1).system
    converted = engines.convert(stock)
    names = sorted(type(f).__name__ for f in converted.getForces())
    assert "CMMotionRemover" not in names
    assert names.count("NonbondedForce") == 1 and names.count("MonteCarloBarostat") == 1
    assert len(names) == stock.getNumForces() - 1
    assert engines.barostat_index(converted) is not None
    assert converted.getNumConstraints() == stock.getNumConstraints()


def test_an_mdeq_runs_on_cupotential_and_says_so(trp_cage, tmp_path):
    queue = JobQueue(tmp_path)
    job = queue.submit("MDeq", trp_cage, resolve(_with(TINY_EXPLICIT, ON_CUDA)), 3)
    done = wait(queue, job.id)
    assert done.status == "completed", done.error
    assert done.result["engine"] == "cupotential" and done.result["platform"] == "CUDA"
    snapshot = done.to_dict()
    assert snapshot["engine"] == "cupotential" and snapshot["cupotential_version"] == "0.3.5"
    assert not [w for w in done.warnings if w["code"] == "cupotential_fallback"]


@pytest.fixture(scope="module")
def equilibrated_on_cuda(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("mdeq-cuda")
    trp_cage = (Path(__file__).parent / "1l2y_model1.pdb").read_text()
    result = run_mdeq(trp_cage, resolve(_with(TINY_EXPLICIT, ON_CUDA)), 3, workdir, lambda p: None, lambda w: None)
    assert result.engine == "cupotential"
    return (workdir / OUTPUT_FILES["system"]).read_text(), (workdir / OUTPUT_FILES["checkpoint"]).read_text()


def test_a_production_run_stopped_mid_chunk_resumes_from_its_cupotential_checkpoint(equilibrated_on_cuda, tmp_path):
    system_pdb, state_xml = equilibrated_on_cuda
    params = resolve_production(_with(TINY_PRODUCTION, ON_CUDA))
    points, warnings = [], []
    with pytest.raises(production.JobCancelled):
        production.run_mdsm(system_pdb, state_xml, params, 5, tmp_path, lambda p: None, warnings.append,
                            should_stop=lambda: len(points) >= 3, on_checkpoint=points.append)
    checkpoint = tmp_path / production.LOCAL_CHECKPOINT
    assert production.checkpoint_engine(checkpoint) == "cupotential"
    last = points[-1]
    assert last["chunk"] == 1 and last["step"] == CHUNK_STEPS + 250  # inside chunk_001

    resume = production.ResumePoint(chunk=last["chunk"], step=last["step"],
                                    state_xml=(tmp_path / production.LOCAL_STATE).read_text(), checkpoint=checkpoint)
    result = production.run_mdsm(system_pdb, state_xml, params, 5, tmp_path, lambda p: None, warnings.append,
                                 resume=resume)
    assert result["engine"] == "cupotential"
    assert not [w for w in warnings if w["code"] == "checkpoint_not_loaded"]
    steps = []
    for index in range(3):
        steps += xtc_steps(tmp_path / production.chunk_files(index)[production.chunk_name(index)])
    assert steps == list(range(FRAME_STEPS, 3 * CHUNK_STEPS + 1, FRAME_STEPS))

    # The same checkpoint is refused by stock OpenMM, which would otherwise load it without complaint.
    stock = resolve_production(_with(TINY_PRODUCTION, {"platform": {"preference": ["CUDA"], "engine": "openmm"}}))
    refused = []
    final = production.ResumePoint(chunk=3, step=3 * CHUNK_STEPS,
                                   state_xml=(tmp_path / production.LOCAL_STATE).read_text(), checkpoint=checkpoint)
    production.run_mdsm(system_pdb, state_xml, stock, 5, tmp_path, lambda p: None, refused.append, resume=final)
    [warning] = [w for w in refused if w["code"] == "checkpoint_not_loaded"]
    assert "written by cupotential" in warning["message"]


def test_a_box_under_three_cutoffs_falls_back_to_stock_openmm(trp_cage, tmp_path):
    small = _with(TINY_EXPLICIT, {**ON_CUDA, "solvent": {"explicit": {"sizing": "box_size", "box_size_nm": 2.6,
                                                                       "box_shape": "cube"}}})
    warnings = []
    result = run_mdeq(trp_cage, resolve(small), 3, tmp_path, lambda p: None, warnings.append)
    assert result.engine == "openmm" and result.platform == "CUDA"
    [fallback] = [w for w in warnings if w["code"] == "cupotential_fallback"]
    assert "too small" in fallback["message"]


def test_opencl_runs_stock_openmm(trp_cage, tmp_path):
    if "OpenCL" not in [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]:
        pytest.skip("no OpenCL platform here")
    warnings = []
    result = run_mdeq(trp_cage, resolve(_with(TINY_EXPLICIT, {"platform": {"preference": ["OpenCL"]}})), 3, tmp_path,
                      lambda p: None, warnings.append)
    assert result.engine == "openmm" and result.platform == "OpenCL"
    assert not [w for w in warnings if w["code"] == "cupotential_fallback"]
