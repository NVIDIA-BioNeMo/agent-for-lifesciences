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

import hashlib
from pathlib import Path

import openmm
import pytest
from openmm import unit
from openmm.app import Modeller, PDBFile
from openmm.app import forcefield as forcefield_module

from app import platform as platform_module
from app.defaults import resolve
from app.platform import build_simulation, plugin_load_failures
from app.prep import PrepError, box_vectors, debye_kappa, is_solvated, prepare
from app.runner import (
    MAX_TRAJECTORY_BYTES,
    TrajectoryTooLargeError,
    check_trajectory_size,
    planned_frames,
    trajectory_limit,
)


def test_kappa_matches_openmm_amber_expression_at_0_15_molar():
    kappa = debye_kappa(0.15, 78.5, 300.0)
    assert kappa.value_in_unit(unit.nanometer**-1) == pytest.approx(1.2703, abs=1e-3)


IMPLICIT = {"solvent": {"model": "implicit"}}
DATA = Path(forcefield_module.__file__).resolve().parent / "data"
# pandegroup/AMBER-FB15 release 1.01, FinalParams/OpenMM/amberfb15.xml, with its
# <Reference> line removed: OpenMM's bundled copy differs from upstream only by
# an accent in one author's name there.
AMBER_FB15_SHA256_WITHOUT_REFERENCE = "80ebb95274271804087ae0e9a9101a96e51f3a1d6b99c885b625816de8d93b41"
# pandegroup/AMBER-FB15 FinalParams/OpenMM/tip3pfb.xml, byte for byte.
TIP3P_FB_SHA256 = "2c8bf8b0d32656ecf68a86a7e984bd48142a0e7c1d79518b59e40c8ad28cd21d"


def test_the_bundled_force_field_is_amber_fb15_release_1_01():
    lines = (DATA / "amberfb15.xml").read_bytes().splitlines(keepends=True)
    body = b"".join(line for line in lines if b"<Reference>" not in line)
    assert hashlib.sha256(body).hexdigest() == AMBER_FB15_SHA256_WITHOUT_REFERENCE
    assert hashlib.sha256((DATA / "tip3pfb.xml").read_bytes()).hexdigest() == TIP3P_FB_SHA256


# Phenol with OpenFF Sage 2.3.0 and NAGL openff-gnn-am1bcc-1.0.0 charges, as
# app.ligands builds it next to AMBER-FB15. Identical under openmmforcefields
# 0.16.0 / OpenMM 8.6.1 and 0.15.1 / 8.4.0; a pin change that moves any
# parameter fails here.
PHENOL_SAGE_NAGL_SHA256 = "5a5b84dcae9757a66955753d1244646db98f58a5a734ad1467dce3f9c8adb511"


def ligand_parameter_digest(system: openmm.System) -> str:
    """Every bonded and nonbonded parameter of a System, rounded, in a stable order."""
    rows = []
    for force in system.getForces():
        if isinstance(force, openmm.HarmonicBondForce):
            rows += sorted(("bond", *force.getBondParameters(i)[:2],
                            *(v._value for v in force.getBondParameters(i)[2:])) for i in range(force.getNumBonds()))
        elif isinstance(force, openmm.HarmonicAngleForce):
            rows += sorted(("angle", *force.getAngleParameters(i)[:3],
                            *(v._value for v in force.getAngleParameters(i)[3:])) for i in range(force.getNumAngles()))
        elif isinstance(force, openmm.PeriodicTorsionForce):
            rows += sorted(("torsion", *force.getTorsionParameters(i)[:5],
                            *(v._value for v in force.getTorsionParameters(i)[5:]))
                           for i in range(force.getNumTorsions()))
        elif isinstance(force, openmm.NonbondedForce):
            rows += [("particle", i, *(v._value for v in force.getParticleParameters(i)))
                     for i in range(force.getNumParticles())]
            rows += sorted(("exception", *force.getExceptionParameters(i)[:2],
                            *(v._value for v in force.getExceptionParameters(i)[2:]))
                           for i in range(force.getNumExceptions()))
    text = "\n".join(" ".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in row) for row in rows)
    return hashlib.sha256(text.encode()).hexdigest()


def phenol_with_sage(cache_dir: Path) -> openmm.System:
    from openmm.app import ForceField, NoCutoff

    from app import ligands
    from app.prep import explicit_forcefield_files

    from .test_ligands import posed_sdf

    params = resolve()
    phenol = ligands.Ligand(molecule=ligands.from_sdf(posed_sdf("c1ccccc1O"), "phenol"), resname="L01",
                            name="phenol", source="sdf")
    ligands.assign_charges([phenol], "nagl", params.prep.ligand.nagl_model, cache_dir=cache_dir)
    forcefield = ForceField(*explicit_forcefield_files(params))
    ligands.register(forcefield, [phenol], params.prep.forcefield.small_molecule, cache_dir=cache_dir)
    topology, _ = ligands.openmm_topology(phenol)
    return forcefield.createSystem(topology, nonbondedMethod=NoCutoff, constraints=None)


def test_sage_and_nagl_parameters_are_the_pinned_ones(tmp_path):
    assert ligand_parameter_digest(phenol_with_sage(tmp_path)) == PHENOL_SAGE_NAGL_SHA256


def test_prepare_builds_a_gbn2_system_with_salt(trp_cage):
    prepared = prepare(trp_cage, resolve(IMPLICIT))
    assert prepared.atoms == prepared.system.getNumParticles() > 250
    gb = [f for f in prepared.system.getForces() if "GB" in f.__class__.__name__ or isinstance(f, openmm.CustomGBForce)]
    assert gb, "no GB force in the system"
    assert prepared.warnings == []


def test_cutoff_nonperiodic_is_accepted(trp_cage):
    prepared = prepare(trp_cage, resolve({"solvent": {"model": "implicit",
                                                      "implicit": {"nonbonded_method": "CutoffNonPeriodic"}}}))
    assert prepared.system.getNumParticles() == prepared.atoms


def test_heterogens_are_removed_with_a_warning(trp_cage):
    ion = "HETATM  999 NA    NA A 100      10.000  10.000  10.000  1.00  0.00          NA"
    structure = trp_cage.replace("END\n", ion + "\nEND\n")
    prepared = prepare(structure, resolve(IMPLICIT))
    assert [w["code"] for w in prepared.warnings] == ["heterogens_removed"]
    assert "NA x1" in prepared.warnings[0]["message"]


def test_a_removed_metal_gets_its_own_warning(trp_cage):
    zinc = "HETATM  999 ZN    ZN A 100      10.000  10.000  10.000  1.00  0.00          ZN"
    prepared = prepare(trp_cage.replace("END\n", zinc + "\nEND\n"), resolve(IMPLICIT))
    assert [w["code"] for w in prepared.warnings] == ["metal_removed"]
    assert "ZN x1" in prepared.warnings[0]["message"]


def _charge(system: openmm.System) -> float:
    nonbonded = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    return sum(nonbonded.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
               for i in range(nonbonded.getNumParticles()))


@pytest.mark.parametrize("shape", ["dodecahedron", "cube", "octahedron"])
def test_explicit_solvent_fills_a_neutral_box_of_each_shape(trp_cage, shape):
    prepared = prepare(trp_cage, resolve({"solvent": {"explicit": {"box_shape": shape}}}), seed=3)
    summary = prepared.summary
    assert prepared.periodic and summary["box_shape"] == shape
    assert summary["waters_added"] > 500 and summary["ions"]["Na+"] > 0 and summary["ions"]["Cl-"] > 0
    assert _charge(prepared.system) == pytest.approx(0.0, abs=1e-4)
    assert summary["solute_atoms"] == len(prepared.solute_indices) == prepared.solute_topology.getNumAtoms() == 304
    names = [f.getName() for f in prepared.system.getForces()]
    assert "MonteCarloBarostat" in names and "restraint_heavy_solute" in names
    nonbonded = next(f for f in prepared.system.getForces() if isinstance(f, openmm.NonbondedForce))
    assert nonbonded.getNonbondedMethod() == openmm.NonbondedForce.PME
    assert nonbonded.getCutoffDistance().value_in_unit(unit.nanometer) == pytest.approx(0.9)
    assert nonbonded.getUseDispersionCorrection()


def test_a_dodecahedron_needs_about_29_percent_less_water_than_a_cube(trp_cage):
    cube = prepare(trp_cage, resolve({"solvent": {"explicit": {"box_shape": "cube"}}})).summary["box_volume_nm3"]
    dodecahedron = prepare(trp_cage, resolve()).summary["box_volume_nm3"]
    assert dodecahedron / cube == pytest.approx(0.707, abs=0.02)


def test_box_size_and_num_waters_sizing(trp_cage):
    sized = prepare(trp_cage, resolve({"solvent": {"explicit": {"sizing": "box_size", "box_size_nm": 4.5}}}))
    a, _, _ = sized.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer)
    assert a[0] == pytest.approx(4.5)
    counted = prepare(trp_cage, resolve({"solvent": {"explicit": {"sizing": "num_waters", "num_waters": 1500}}}))
    assert counted.summary["waters"] + sum(counted.summary["ions"].values()) == 1500


@pytest.mark.parametrize("shape", ["cube", "dodecahedron", "octahedron"])
def test_box_vectors_are_the_shapes_modeller_builds(shape):
    ours = box_vectors(3.0, shape).value_in_unit(unit.nanometer)
    modellers = Modeller._computeBoxVectors(None, 3.0, shape)
    for mine, theirs in zip(ours, modellers):
        assert list(mine) == pytest.approx(list(theirs))


def test_an_already_solvated_structure_is_used_as_it_is(trp_cage, tmp_path):
    first = prepare(trp_cage, resolve(), seed=3)
    with open(tmp_path / "solvated.pdb", "w") as handle:
        PDBFile.writeFile(first.topology, first.positions, handle)
    solvated = (tmp_path / "solvated.pdb").read_text()
    assert is_solvated(PDBFile(str(tmp_path / "solvated.pdb")).topology)
    assert not is_solvated(PDBFile(str(Path(__file__).parent / "1l2y_model1.pdb")).topology)

    again = prepare(solvated, resolve(), seed=3)
    assert [w["code"] for w in again.warnings] == ["solvated_input"]
    assert again.summary["waters_added"] == 0
    assert again.atoms == first.atoms


def test_crambins_disulfides_are_bonded_and_parametrized():
    crambin = (Path(__file__).parent / "1crn.pdb").read_text()
    prepared = prepare(crambin, resolve({"solvent": {"explicit": {"padding_nm": 0.8}}}))
    bonded = {(a.residue.id, b.residue.id) for a, b in prepared.topology.bonds()
              if a.name == "SG" and b.name == "SG"}
    assert {tuple(sorted(pair, key=int)) for pair in bonded} == {("3", "40"), ("4", "32"), ("16", "26")}


def test_a_structure_without_protein_is_refused():
    water = "HETATM    1  O   HOH A   1       0.000   0.000   0.000  1.00  0.00           O\nEND\n"
    with pytest.raises(PrepError, match="no protein"):
        prepare(water, resolve(IMPLICIT))


def test_hip_plugin_failures_are_not_reported(monkeypatch):
    monkeypatch.setattr(openmm.Platform, "getPluginLoadFailures", staticmethod(lambda: (
        "Error loading library /opt/conda/lib/plugins/libOpenMMHIP.so: libhiprtc.so.6: cannot open",
        "Error loading library /opt/conda/lib/plugins/libOpenMMCUDA.so: libcuda.so.1: cannot open",
    )))
    assert plugin_load_failures() == [
        "Error loading library /opt/conda/lib/plugins/libOpenMMCUDA.so: libcuda.so.1: cannot open"
    ]


def test_falling_back_to_cpu_is_a_warning(trp_cage):
    prepared = prepare(trp_cage, resolve())

    def make(platform, properties, engine):
        integrator = openmm.LangevinMiddleIntegrator(300, 1, 0.002)
        return openmm.app.Simulation(prepared.topology, prepared.system, integrator, platform, properties)

    choice = build_simulation(make, ["CUDA", "CPU"], "mixed")
    if choice.platform == "CUDA":
        pytest.skip("a GPU is visible here, so there is nothing to fall back from")
    assert choice.platform == "CPU"
    assert [w["code"] for w in choice.warnings] == ["cpu_fallback"]
    assert "CUDA" in choice.warnings[0]["message"]


def test_a_platform_that_fails_at_context_creation_falls_through(trp_cage, monkeypatch):
    prepared = prepare(trp_cage, resolve())
    monkeypatch.setattr(platform_module, "available_platforms", lambda: ["CUDA", "CPU"])
    real_get = openmm.Platform.getPlatformByName

    def make(platform, properties, engine):
        if properties.get("Precision"):
            raise openmm.OpenMMException("No compatible CUDA device is available")
        integrator = openmm.LangevinMiddleIntegrator(300, 1, 0.002)
        return openmm.app.Simulation(prepared.topology, prepared.system, integrator, real_get("CPU"), {})

    monkeypatch.setattr(openmm.Platform, "getPlatformByName", staticmethod(lambda name: real_get("CPU")))
    choice = build_simulation(make, ["CUDA", "CPU"], "mixed")
    assert choice.platform == "CPU"
    assert "No compatible CUDA device" in choice.warnings[0]["message"]


def test_the_size_guard_names_the_fix():
    postgres_limit = 20 * 1024 * 1024
    ten_ns = planned_frames(resolve(duration_ps=10_000.0))
    with pytest.raises(TrajectoryTooLargeError, match="trajectory_interval_ps"):
        check_trajectory_size(atoms=1231, frames=ten_ns, limit=postgres_limit)
    check_trajectory_size(atoms=1231, frames=planned_frames(resolve()), limit=postgres_limit)
    check_trajectory_size(atoms=1231, frames=ten_ns)


def test_a_job_may_lower_the_limit_but_not_raise_it_past_the_service_ceiling():
    assert trajectory_limit(None) == MAX_TRAJECTORY_BYTES
    assert trajectory_limit(1024) == 1024
    assert trajectory_limit(MAX_TRAJECTORY_BYTES * 10) == MAX_TRAJECTORY_BYTES


def _samples(densities, volumes, temperatures, stage="npt_free"):
    from app.runner import BoxSample

    return [BoxSample(stage, v, d, t) for d, v, t in zip(densities, volumes, temperatures)]


def test_a_settled_box_passes_every_convergence_check():
    from app.runner import evaluate_convergence

    checks = resolve().equilibration.convergence_checks
    report = evaluate_convergence(_samples([1.02] * 40, [37.0] * 40, [300.5] * 40), checks, 300.0)
    assert report["passed"] is True and report["samples"] == 20
    assert {c["name"] for c in report["checks"]} == {"density_g_ml", "temperature_k", "volume_drift_percent"}


def test_a_drifting_box_or_a_wrong_density_fails_by_name():
    from app.runner import evaluate_convergence

    checks = resolve().equilibration.convergence_checks
    shrinking = evaluate_convergence(
        _samples([1.02] * 40, [40.0 - 0.1 * i for i in range(40)], [300.0] * 40), checks, 300.0)
    assert shrinking["passed"] is False
    assert [c["name"] for c in shrinking["checks"] if not c["passed"]] == ["volume_drift_percent"]
    vacuum = evaluate_convergence(_samples([0.6] * 40, [37.0] * 40, [300.0] * 40), checks, 300.0)
    assert [c["name"] for c in vacuum["checks"] if not c["passed"]] == ["density_g_ml"]


def test_only_the_last_npt_stage_is_judged_and_too_few_samples_is_not_a_verdict():
    from app.runner import evaluate_convergence

    checks = resolve().equilibration.convergence_checks
    earlier = _samples([0.5] * 10, [50.0] * 10, [200.0] * 10, stage="npt_restr")
    report = evaluate_convergence(earlier + _samples([1.02] * 10, [37.0] * 10, [300.0] * 10), checks, 300.0)
    assert report["passed"] is True and report["stage"] == "npt_free"
    assert evaluate_convergence(_samples([1.0] * 3, [37.0] * 3, [300.0] * 3), checks, 300.0)["passed"] is None
    assert evaluate_convergence([], checks, 300.0)["passed"] is None


def test_restraints_and_the_barostat_follow_each_stage(trp_cage):
    from app.runner import _restrain_to_current, _set_barostat, _set_restraints

    params = resolve()
    prepared = prepare(trp_cage, params)
    integrator = openmm.LangevinMiddleIntegrator(300, 1, 0.002)
    simulation = openmm.app.Simulation(prepared.topology, prepared.system, integrator,
                                       openmm.Platform.getPlatformByName("CPU"))
    simulation.context.setPositions(prepared.positions)
    simulation.context.setPeriodicBoxVectors(*prepared.topology.getPeriodicBoxVectors())
    heat, restrained, free = params.active_stages()
    barostat = prepared.system.getForce(prepared.barostat_index)

    _set_restraints(simulation, prepared, None)
    assert simulation.context.getParameter("restraint_heavy_k") == 0.0
    _restrain_to_current(simulation, prepared)
    _set_restraints(simulation, prepared, heat)
    _set_barostat(simulation, prepared, heat, params)
    assert simulation.context.getParameter("restraint_heavy_k") == 1000.0 and barostat.getFrequency() == 0
    _set_restraints(simulation, prepared, restrained)
    _set_barostat(simulation, prepared, restrained, params)
    assert simulation.context.getParameter("restraint_heavy_k") == 100.0 and barostat.getFrequency() == 25
    _set_restraints(simulation, prepared, free)
    assert simulation.context.getParameter("restraint_heavy_k") == 0.0
    # At the reference positions a restraint costs nothing, whatever its strength.
    _set_restraints(simulation, prepared, heat)
    restraint = next(i for i, f in enumerate(prepared.system.getForces()) if f.getName() == "restraint_heavy_solute")
    prepared.system.getForce(restraint).setForceGroup(31)
    simulation.context.reinitialize(preserveState=True)
    energy = simulation.context.getState(getEnergy=True, groups={31}).getPotentialEnergy()
    assert energy.value_in_unit(unit.kilojoule_per_mole) == pytest.approx(0.0, abs=1e-6)
