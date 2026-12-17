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

"""MDeq: minimize, then run the equilibration stages, writing the last one.

Coordinates are written by OpenMM's own DCDFile, StateDataReporter, PDBFile
and XmlSerializer. The reporters defined here only measure progress, refresh
the latest frame for peeking, sample the box for the convergence report, and
pick the solute's atoms out of each frame with NumPy indexing (OpenMM's own
atomSubset builds one unit-tagged object per atom per frame).
"""

from __future__ import annotations

import gc
import os
import time
from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

import numpy as np
import openmm
from openmm import LangevinMiddleIntegrator, XmlSerializer, unit
from openmm.app import DCDFile, DCDReporter, PDBFile, Simulation, StateDataReporter

from . import engine as engines
from .defaults import ConvergenceChecks, MDParameters, Stage
from .platform import PlatformChoice, build_simulation
from .analysis import PocketFit, pocket_fit
from .ligands import to_sdf
from .prep import RESTRAINT_PARAMETER, PreparedSystem, prepare

# Bytes of one DCD frame per atom (three float32 coordinates); headers ignored.
DCD_BYTES_PER_ATOM_FRAME = 12
# The service's own ceiling. Each job may ask for less: the backend sends the
# limit its storage can take (20 MB in Postgres, far more in a blob store).
# Under 5 GB, the most one presigned PUT may upload.
MAX_TRAJECTORY_BYTES = int(os.environ.get("MD_MAX_TRAJECTORY_BYTES", 4 * 1024**3))
# Steps of a temperature ramp (start_temperature_k to the target).
HEATING_INCREMENTS = 20
MOLAR_GAS_CONSTANT = 0.00831446261815324  # kJ / (mol K)
G_ML_PER_DALTON_NM3 = 1.66053906660e-3  # 1 amu per nm^3 in g/mL

OUTPUT_FILES = {
    "topology": "topology.pdb",      # the trajectory's atoms, first recorded frame
    "trajectory": "trajectory.dcd",
    "state": "state.csv",
    "system": "system.pdb",          # the whole prepared system, final frame, with its box
    "checkpoint": "state.xml",       # OpenMM State: positions, velocities, box (Stage 4 starts here)
    "ligands": "ligands.sdf",        # the ligands with their partial charges (only when there are ligands)
    "prmtop": "system.prmtop",       # AMBER topology with force-field charges/LJ for GIST (when ParmEd succeeds)
}
LATEST_FRAME = "latest.pdb"


class JobCancelled(Exception):
    """The job was asked to stop; raised from the progress reporter."""


class TrajectoryTooLargeError(ValueError):
    """The requested trajectory would exceed the storage cap (ADR 0002 interim)."""


@dataclass
class RunResult:
    atoms: int
    frames: int
    platform: str
    device: str
    engine: str = engines.OPENMM
    trajectory_atoms: int = 0
    forcefield: list[str] = field(default_factory=list)
    preparation: dict[str, Any] = field(default_factory=dict)
    convergence: Optional[dict[str, Any]] = None


def _steps(duration_ps: float, timestep_fs: float) -> int:
    return int(round(duration_ps * 1000.0 / timestep_fs))


def planned_frames(params: MDParameters) -> int:
    recorded = params.active_stages()[-1]
    interval = max(1, _steps(params.output.trajectory_interval_ps, recorded.timestep_fs))
    return _steps(recorded.duration_ps, recorded.timestep_fs) // interval


def trajectory_limit(requested: Optional[int]) -> int:
    return min(requested, MAX_TRAJECTORY_BYTES) if requested else MAX_TRAJECTORY_BYTES


def check_trajectory_size(atoms: int, frames: int, limit: int = MAX_TRAJECTORY_BYTES) -> None:
    size = atoms * frames * DCD_BYTES_PER_ATOM_FRAME
    if size > limit:
        raise TrajectoryTooLargeError(
            f"The trajectory would be {size / 2**20:.1f} MB ({frames} frames x {atoms} atoms), over the "
            f"{limit / 2**20:.0f} MB limit. Raise output.trajectory_interval_ps or shorten the run."
        )


def _next(simulation: Simulation, interval: int) -> int:
    return interval - simulation.currentStep % interval


class _ProgressReporter:
    """Reports progress every ``interval`` steps and writes the latest frame every ``peek_interval``."""

    def __init__(self, interval: int, peek_interval: int, on_step: Callable[[Simulation, openmm.State], None],
                 write_peek: Callable[[openmm.State], None]):
        self._interval = max(1, interval)
        self._peek_interval = max(1, peek_interval)
        self._on_step = on_step
        self._write_peek = write_peek
        self._since_peek = 0

    def describeNextReport(self, simulation: Simulation):
        # Unwrapped, so the solute stays whole in the peek; energies for the live stats.
        return {"steps": _next(simulation, self._interval), "periodic": False, "include": ["positions", "energy"]}

    def report(self, simulation: Simulation, state: openmm.State) -> None:
        self._on_step(simulation, state)
        self._since_peek += self._interval
        if self._since_peek >= self._peek_interval:
            self._since_peek = 0
            self._write_peek(state)


class SubsetDCDReporter:
    """DCD frames of a subset of atoms (the solute), unwrapped so molecules stay whole."""

    def __init__(self, path: Path, interval: int, indices: list[int], topology):
        self._path = path
        self._interval = max(1, interval)
        self._indices = np.asarray(indices, dtype=np.int64)
        self._topology = topology
        self._handle = None
        self._dcd: Optional[DCDFile] = None

    def describeNextReport(self, simulation: Simulation):
        return {"steps": _next(simulation, self._interval), "periodic": False, "include": ["positions"]}

    def report(self, simulation: Simulation, state: openmm.State) -> None:
        if self._dcd is None:
            self._handle = open(self._path, "wb")
            self._dcd = DCDFile(self._handle, self._topology, simulation.integrator.getStepSize(),
                                simulation.currentStep, self._interval)
        positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)[self._indices]
        box = state.getPeriodicBoxVectors() if self._topology.getPeriodicBoxVectors() is not None else None
        self._dcd.writeModel(positions * unit.nanometer, periodicBoxVectors=box)

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __del__(self):
        self.close()


@dataclass
class BoxSample:
    stage: str
    volume_nm3: float
    density_g_ml: float
    temperature_k: float
    ligand_rmsd_nm: Optional[float] = None


class _BoxSampler:
    """Volume, density and temperature during NPT stages, for the convergence report."""

    def __init__(self, interval: int, stage: str, mass_amu: float, dof: int, samples: list[BoxSample],
                 pocket: Optional[PocketFit] = None):
        self._interval = max(1, interval)
        self._stage = stage
        self._mass = mass_amu
        self._dof = dof
        self._samples = samples
        self._pocket = pocket

    def describeNextReport(self, simulation: Simulation):
        include = ["energy", "positions"] if self._pocket is not None else ["energy"]
        return {"steps": _next(simulation, self._interval), "periodic": False, "include": include}

    def report(self, simulation: Simulation, state: openmm.State) -> None:
        volume = state.getPeriodicBoxVolume().value_in_unit(unit.nanometer**3)
        kinetic = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
        rmsd = None
        if self._pocket is not None:
            rmsd = self._pocket.rmsd(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        self._samples.append(BoxSample(
            self._stage, volume, self._mass / volume * G_ML_PER_DALTON_NM3,
            2.0 * kinetic / (self._dof * MOLAR_GAS_CONSTANT), rmsd,
        ))


def degrees_of_freedom(system: openmm.System, integrator_removes_com: bool = False) -> int:
    """Massive particles, less constraints and removed centre-of-mass motion.

    As StateDataReporter counts them, except that cuPotential's integrator
    removes the centre-of-mass motion itself (``integrator_removes_com``), with
    no CMMotionRemover in the System for StateDataReporter to see.
    """
    dof = 3 * sum(1 for i in range(system.getNumParticles()) if system.getParticleMass(i) > 0 * unit.dalton)
    dof -= sum(1 for i in range(system.getNumConstraints())
               if system.getParticleMass(system.getConstraintParameters(i)[0]) > 0 * unit.dalton
               and system.getParticleMass(system.getConstraintParameters(i)[1]) > 0 * unit.dalton)
    if integrator_removes_com or any(isinstance(force, openmm.CMMotionRemover) for force in system.getForces()):
        dof -= 3
    return dof


def adopt(prepared: PreparedSystem, choice: PlatformChoice) -> None:
    """Point ``prepared`` at the System the Simulation runs, which cuPotential replaces with a converted copy."""
    prepared.system = choice.simulation.system
    if prepared.barostat_index is not None:
        prepared.barostat_index = engines.barostat_index(prepared.system)


def evaluate_convergence(samples: list[BoxSample], checks: ConvergenceChecks, target_k: float) -> dict[str, Any]:
    """Pass/fail over the second half of the last NPT stage's samples."""
    if not samples:
        return {"passed": None, "reason": "no NPT stage was run", "checks": []}
    last = samples[-1].stage
    stage = [s for s in samples if s.stage == last]
    window = stage[len(stage) // 2:]
    if len(window) < 4:
        return {"passed": None, "stage": last, "reason": "too few samples to judge (lengthen the last NPT stage)",
                "checks": []}
    density = float(np.mean([s.density_g_ml for s in window]))
    temperature = float(np.mean([s.temperature_k for s in window]))
    quarter = max(1, len(window) // 4)
    early = float(np.mean([s.volume_nm3 for s in window[:quarter]]))
    late = float(np.mean([s.volume_nm3 for s in window[-quarter:]]))
    drift = abs(late - early) / early * 100.0
    low, high = checks.density_g_ml
    results = [
        {"name": "density_g_ml", "value": round(density, 4), "limit": [low, high], "passed": low <= density <= high},
        {"name": "temperature_k", "value": round(temperature, 2),
         "limit": [target_k - checks.temperature_tolerance_k, target_k + checks.temperature_tolerance_k],
         "passed": abs(temperature - target_k) <= checks.temperature_tolerance_k},
        {"name": "volume_drift_percent", "value": round(drift, 3), "limit": checks.max_volume_drift_percent,
         "passed": drift <= checks.max_volume_drift_percent},
    ]
    rmsds = [s.ligand_rmsd_nm for s in window if s.ligand_rmsd_nm is not None]
    if rmsds:
        mean = float(np.mean(rmsds))
        results.append({"name": "ligand_rmsd_nm", "value": round(mean, 4), "max": round(float(np.max(rmsds)), 4),
                        "limit": checks.max_ligand_rmsd_nm, "passed": mean <= checks.max_ligand_rmsd_nm})
    return {"passed": all(r["passed"] for r in results), "stage": last, "samples": len(window), "checks": results}


def live_stats(state: openmm.State, mass_amu: float, dof: int, periodic: bool) -> dict[str, float]:
    """Temperature, potential energy and (periodic) density and volume of one state, for the live overlay."""
    stats = {
        "temperature_k": round(2.0 * state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
                               / (dof * MOLAR_GAS_CONSTANT), 2),
        "potential_energy_kj_mol": round(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole), 1),
    }
    if periodic:
        volume = state.getPeriodicBoxVolume().value_in_unit(unit.nanometer**3)
        stats.update(density_g_ml=round(mass_amu / volume * G_ML_PER_DALTON_NM3, 4), box_volume_nm3=round(volume, 2))
    return stats


def frame_stamp(state: openmm.State) -> str:
    """The REMARK that says which instant a peek frame shows."""
    return f"REMARK   1 AEVOM simulated_ps={state.getTime().value_in_unit(unit.picosecond):.3f} step={state.getStepCount()}"


def write_frame(topology, positions, path: Path, remark: Optional[str] = None) -> None:
    """Write a PDB atomically, so a reader never sees half a file."""
    temporary = path.with_suffix(".tmp")
    with open(temporary, "w") as handle:
        if remark:
            handle.write(remark + "\n")
        PDBFile.writeFile(topology, positions, handle)
    os.replace(temporary, path)


def _export_prmtop(topology, system: openmm.System, positions, path: Path) -> bool:
    """Export an AMBER prmtop with exact OpenMM force-field charges & LJ via ParmEd."""
    try:
        import parmed as pmd

        struct = pmd.openmm.load_topology(topology, system, xyz=positions)
        # OpenMM constrained H-bonds (e.g., rigid TIP3P-FB water O-H / H-H) lack a
        # HarmonicBondForce entry; ParmEd's AmberParm writer requires a BondType on every bond.
        for bond in struct.bonds:
            if bond.type is None:
                req = float(bond.measure()) if bond.atom1.xx is not None else 1.0
                bt = pmd.BondType(0.0, req, list=struct.bond_types)
                struct.bond_types.append(bt)
                bond.type = bt
        temporary = path.with_suffix(".tmp.prmtop")
        struct.save(str(temporary), overwrite=True)
        if temporary.exists() and temporary.stat().st_size > 0:
            os.replace(temporary, path)
            return True
    except Exception as exc:
        logger.info("ParmEd prmtop export skipped (%s)", exc)
    return False


def _subset(state: openmm.State, indices: np.ndarray) -> unit.Quantity:
    return state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)[indices] * unit.nanometer


def _set_restraints(simulation: Simulation, prepared: PreparedSystem, stage: Optional[Stage]) -> None:
    for kind, parameter in RESTRAINT_PARAMETER.items():
        if any(f.getName() == f"restraint_{kind}" for f in prepared.system.getForces()):
            strength = stage.restraint_k_kj_mol_nm2 if stage is not None and stage.restraint == kind else 0.0
            simulation.context.setParameter(parameter, strength)


def _restrain_to_current(simulation: Simulation, prepared: PreparedSystem) -> None:
    """Move every restraint's reference to the current (minimized) positions."""
    positions = simulation.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    for force in prepared.system.getForces():
        if isinstance(force, openmm.CustomExternalForce) and force.getName().startswith("restraint_"):
            for i in range(force.getNumParticles()):
                index, _ = force.getParticleParameters(i)
                force.setParticleParameters(i, index, positions[index].tolist())
            force.updateParametersInContext(simulation.context)


def _set_barostat(simulation: Simulation, prepared: PreparedSystem, stage: Stage, params: MDParameters) -> None:
    if prepared.barostat_index is None:
        return
    barostat = prepared.system.getForce(prepared.barostat_index)
    frequency = params.barostat.frequency_steps if stage.ensemble == "NPT" else 0
    if barostat.getFrequency() != frequency:
        barostat.setFrequency(frequency)
        simulation.context.reinitialize(preserveState=True)


def _set_temperature(simulation: Simulation, prepared: PreparedSystem, kelvin: float) -> None:
    simulation.integrator.setTemperature(kelvin * unit.kelvin)
    if prepared.barostat_index is not None:
        simulation.context.setParameter(openmm.MonteCarloBarostat.Temperature(), kelvin)


def run_mdeq(
    structure_pdb: str,
    params: MDParameters,
    seed: int,
    workdir: Path,
    update: Callable[[dict], None],
    warn: Callable[[dict[str, str]], None],
    should_stop: Callable[[], bool] = lambda: False,
    max_trajectory_bytes: Optional[int] = None,
    ligand_specs: Optional[list[dict[str, Any]]] = None,
) -> RunResult:
    """Run one MDeq job. ``update`` receives progress dicts; ``warn`` receives warnings.

    ``should_stop`` is checked at every progress report and between phases;
    when it returns True the run raises JobCancelled.
    """
    update({"phase": "prep", "fraction": 0.0})
    prepared = prepare(structure_pdb, params, seed, ligand_specs)
    for warning in prepared.warnings:
        warn(warning)
    stages = params.active_stages()
    solute = np.asarray(prepared.solute_indices, dtype=np.int64)
    record_solute = params.output.trajectory_atoms == "solute"
    trajectory_atoms = len(solute) if record_solute else prepared.atoms
    frames = planned_frames(params)
    check_trajectory_size(trajectory_atoms, frames, trajectory_limit(max_trajectory_bytes))

    target = params.integrator.temperature_k
    first_temperature = stages[0].start_temperature_k or target
    friction = params.integrator.friction_per_ps / unit.picosecond

    def make(platform: openmm.Platform, properties: dict[str, str], engine: str) -> Simulation:
        system = prepared.system
        new_integrator = LangevinMiddleIntegrator
        if engine == engines.CUPOTENTIAL:
            system, new_integrator = engines.convert(prepared.system), engines.integrator
        integrator = new_integrator(first_temperature * unit.kelvin, friction, stages[0].timestep_fs * unit.femtoseconds)
        integrator.setRandomNumberSeed(seed)
        simulation = Simulation(prepared.topology, system, integrator, platform, properties)
        simulation.context.setPositions(prepared.positions)
        if prepared.topology.getPeriodicBoxVectors() is not None:
            simulation.context.setPeriodicBoxVectors(*prepared.topology.getPeriodicBoxVectors())
        return simulation

    choice = build_simulation(make, list(params.platform.preference), params.platform.precision,
                              params.platform.engine, engines.ineligible(params))
    for warning in choice.warnings:
        warn(warning)
    adopt(prepared, choice)
    simulation = choice.simulation
    base = {"platform": choice.platform, "device": choice.device, "engine": choice.engine, "atoms": prepared.atoms}

    def write_peek(state: openmm.State) -> None:
        write_frame(prepared.solute_topology, _subset(state, solute), workdir / LATEST_FRAME, frame_stamp(state))

    if should_stop():
        raise JobCancelled()
    update({**base, "phase": "minimize", "fraction": 0.0})
    _set_restraints(simulation, prepared, None)
    simulation.minimizeEnergy(
        tolerance=params.equilibration.minimize.tolerance_kj_mol_nm * unit.kilojoule_per_mole / unit.nanometer,
        maxIterations=params.equilibration.minimize.max_iterations,
    )
    _restrain_to_current(simulation, prepared)
    pocket = None
    if prepared.ligands:
        minimized = simulation.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        pocket = pocket_fit(prepared.topology, minimized,
                            [i for ligand in prepared.ligands for i in ligand.atom_indices])
    simulation.context.setVelocitiesToTemperature(first_temperature * unit.kelvin, seed)

    total_ps = sum(stage.duration_ps for stage in stages)
    done_ps = 0.0
    md_started = time.monotonic()
    samples: list[BoxSample] = []
    mass = sum(prepared.system.getParticleMass(i).value_in_unit(unit.dalton)
               for i in range(prepared.system.getNumParticles()))
    dof = degrees_of_freedom(prepared.system, choice.engine == engines.CUPOTENTIAL)
    trajectory_writer: Any = None

    for index, stage in enumerate(stages):
        if should_stop():
            raise JobCancelled()
        steps = _steps(stage.duration_ps, stage.timestep_fs)
        if steps == 0:
            continue
        timestep_ps = stage.timestep_fs / 1000.0
        simulation.integrator.setStepSize(stage.timestep_fs * unit.femtoseconds)
        _set_restraints(simulation, prepared, stage)
        _set_barostat(simulation, prepared, stage, params)
        recorded = index == len(stages) - 1
        simulation.reporters.clear()
        stage_start_ps = done_ps
        simulation.currentStep = 0

        def on_step(sim: Simulation, state: openmm.State, stage_name: str = stage.name,
                    stage_start_ps: float = stage_start_ps, timestep_ps: float = timestep_ps) -> None:
            if should_stop():
                raise JobCancelled()
            simulated_ps = stage_start_ps + sim.currentStep * timestep_ps
            elapsed = time.monotonic() - md_started
            ps_per_second = simulated_ps / elapsed if elapsed > 0 else 0.0
            update({
                **base,
                "phase": stage_name,
                "fraction": min(1.0, simulated_ps / total_ps) if total_ps else 1.0,
                "simulated_ps": round(simulated_ps, 3),
                "total_ps": total_ps,
                "ns_per_day": round(ps_per_second * 86.4, 1),
                "eta_s": round((total_ps - simulated_ps) / ps_per_second, 1) if ps_per_second else None,
                **live_stats(state, mass, dof, prepared.periodic),
            })

        progress_steps = max(1, _steps(min(1.0, stage.duration_ps / 20), stage.timestep_fs))
        peek_steps = max(1, _steps(params.output.peek_frame_interval_ps, stage.timestep_fs))
        state_steps = max(1, _steps(params.output.state_data_interval_ps, stage.timestep_fs))
        simulation.reporters.append(_ProgressReporter(progress_steps, peek_steps, on_step, write_peek))
        if stage.ensemble == "NPT" and prepared.barostat_index is not None:
            simulation.reporters.append(_BoxSampler(state_steps, stage.name, mass, dof, samples, pocket))
        if recorded:
            state = simulation.context.getState(getPositions=True)
            if record_solute:
                write_frame(prepared.solute_topology, _subset(state, solute), workdir / OUTPUT_FILES["topology"])
            else:
                write_frame(simulation.topology, state.getPositions(), workdir / OUTPUT_FILES["topology"])
            write_peek(state)
            frame_steps = max(1, _steps(params.output.trajectory_interval_ps, stage.timestep_fs))
            trajectory_path = workdir / OUTPUT_FILES["trajectory"]
            if record_solute:
                trajectory_writer = SubsetDCDReporter(trajectory_path, frame_steps, solute.tolist(),
                                                      prepared.solute_topology)
            else:
                trajectory_writer = DCDReporter(str(trajectory_path), frame_steps)
            simulation.reporters.append(trajectory_writer)
            simulation.reporters.append(StateDataReporter(
                str(workdir / OUTPUT_FILES["state"]), state_steps, step=True, time=True,
                potentialEnergy=True, kineticEnergy=True, temperature=True,
                volume=prepared.periodic, density=prepared.periodic, speed=True,
            ))
        if stage.start_temperature_k is not None and stage.start_temperature_k != target:
            done = 0
            for i in range(HEATING_INCREMENTS):
                chunk = steps * (i + 1) // HEATING_INCREMENTS - done
                kelvin = stage.start_temperature_k + (target - stage.start_temperature_k) * (i + 1) / HEATING_INCREMENTS
                _set_temperature(simulation, prepared, kelvin)
                if chunk:
                    simulation.step(chunk)
                    done += chunk
        else:
            _set_temperature(simulation, prepared, target)
            simulation.step(steps)
        done_ps += stage.duration_ps

    # Reporters close their files only when collected.
    if isinstance(trajectory_writer, SubsetDCDReporter):
        trajectory_writer.close()
    simulation.reporters.clear()
    trajectory_writer = None
    gc.collect()

    final = simulation.context.getState(getPositions=True, getVelocities=True, getParameters=True, getEnergy=True)
    write_peek(final)
    wrapped = simulation.context.getState(getPositions=True, enforcePeriodicBox=prepared.periodic)
    topology = prepared.topology
    if prepared.periodic:
        topology.setPeriodicBoxVectors(final.getPeriodicBoxVectors())
    from .prep import format_residue_map_remarks

    write_frame(
        topology,
        wrapped.getPositions(),
        workdir / OUTPUT_FILES["system"],
        remark=format_residue_map_remarks(prepared.residue_map) or None,
    )
    with open(workdir / OUTPUT_FILES["checkpoint"], "w") as handle:
        handle.write(XmlSerializer.serialize(final))
    if prepared.ligands:
        (workdir / OUTPUT_FILES["ligands"]).write_text(
            to_sdf(prepared.ligands, final.getPositions(asNumpy=True).value_in_unit(unit.nanometer)))
    if _export_prmtop(topology, prepared.system, wrapped.getPositions(), workdir / OUTPUT_FILES["prmtop"]):
        prepared.summary["has_prmtop"] = True

    convergence = None
    if prepared.periodic:
        convergence = evaluate_convergence(samples, params.equilibration.convergence_checks, target)
        if convergence["passed"] is False:
            failed = ", ".join(f"{c['name']} {c['value']} (limit {c['limit']})"
                               for c in convergence["checks"] if not c["passed"])
            warn({"code": "not_converged",
                  "message": f"The equilibration did not settle: {failed}. Run it longer before production."})

    elapsed = time.monotonic() - md_started
    update({
        **base,
        "phase": "done",
        "fraction": 1.0,
        "simulated_ps": total_ps,
        "total_ps": total_ps,
        "ns_per_day": round(total_ps / elapsed * 86.4, 1) if elapsed > 0 else None,
        "eta_s": 0.0,
        **live_stats(final, mass, dof, prepared.periodic),
    })
    return RunResult(prepared.atoms, frames, choice.platform, choice.device, choice.engine,
                     trajectory_atoms=trajectory_atoms, forcefield=prepared.forcefield,
                     preparation=prepared.summary, convergence=convergence)
