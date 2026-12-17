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

"""MDsm: production MD continuing from an MDeq's system and state.

The run is cut into chunks (10 ns by default). Each chunk is its own XTC file,
closed with a portable State XML and a CSV log, so a finished chunk can be
stored, analysed and resumed from while the run goes on. Inside a chunk a
binary checkpoint every checkpoint_interval_ns is the local restart point.

Coordinates are written by OpenMM's XTCFile; the reporter here only selects
the atoms with NumPy indexing. The playback copy is built at the end with
MDTraj (imaging, superposition, solute selection, stride).
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
import numpy as np
import openmm
from openmm import LangevinMiddleIntegrator, XmlSerializer, unit
from openmm.app import Modeller, PDBFile, Simulation, StateDataReporter, XTCFile

from .analysis import (
    HBOND_ANGLE_DEG,
    HBOND_DISTANCE_NM,
    HydrationAccumulator,
    PocketFit,
    build_hydration_spec,
    carry_center,
    pocket_fit,
)
from .analysis import nearest_images as _nearest_images
from . import engine as engines
from .defaults import MDParameters
from .ligands import to_sdf
from .platform import build_simulation
from .prep import RESTRAINT_PARAMETER, SOLVENT_IONS, WATER_RESIDUES, ion_indices, load_prepared
from .runner import (
    LATEST_FRAME,
    JobCancelled,
    _subset,
    adopt,
    degrees_of_freedom,
    frame_stamp,
    live_stats,
    write_frame,
)

# Estimated XTC size per atom per frame (compressed); the guard and the
# backend's quota arithmetic use it.
XTC_BYTES_PER_ATOM_FRAME = 4
# Wall time of production measured on CPU before the long-run decision.
CPU_BENCHMARK_S = float(os.environ.get("MD_CPU_BENCHMARK_S", "30"))
# Yang, Hu and Lill (JCIM 2014) measured hydration-site agreement against binding-site
# RMSD: over 80% of sites pair up below 0.5 A and about a third do by 1.5 A. A run that
# lets the site move further than this is not reporting one pocket's hydration.
SITE_DEFORMATION_LIMIT_A = 0.5
BYTES_PER_DECODED_ATOM_FRAME = 12

PRODUCTION_FILES = {
    "topology": "topology.pdb",             # the recorded atoms, first frame, with the box
    "checkpoint": "state.xml",              # final State: positions, velocities, box
    "viewing_topology": "viewing_topology.pdb",
    "viewing": "viewing.xtc",
    "ligands": "ligands.sdf",               # the ligands with their partial charges (only with ligands)
    "hydration": "hydration_sites.json",    # hydration sites (only with production.hydration.enabled)
}
LOCAL_CHECKPOINT = "checkpoint.chk"         # binary, this platform only
# The engine that wrote the binary checkpoint. A stock OpenMM Context loads a
# cuPotential checkpoint without complaint, so one is only loaded by its own engine.
CHECKPOINT_ENGINE_SUFFIX = ".engine"
LOCAL_STATE = "checkpoint.xml"              # portable twin of the binary checkpoint


class CpuLongRunRefused(ValueError):
    """A CPU run projected longer than the threshold, without allow_cpu_long_run."""


def chunk_name(index: int) -> str:
    return f"chunk_{index:03d}"


def chunk_files(index: int) -> dict[str, str]:
    """Output names of one chunk and their files."""
    name = chunk_name(index)
    return {name: f"{name}.xtc", f"{name}_state": f"{name}.state.xml", f"{name}_log": f"{name}.csv"}


def output_file(name: str) -> Optional[str]:
    """The file behind an output name, chunks included; None if there is no such output."""
    if name in PRODUCTION_FILES:
        return PRODUCTION_FILES[name]
    if name.startswith("chunk_"):
        try:
            index = int(name.split("_")[1])
        except (IndexError, ValueError):
            return None
        return chunk_files(index).get(name)
    return None


@dataclass
class ResumePoint:
    """Where a production run starts again.

    ``chunk`` and ``step`` locate it; the state is either a binary checkpoint
    on this machine or a portable State XML. ``earlier_chunks`` maps chunk
    files written before a backend-driven resume to URLs to fetch them from.
    """

    chunk: int = 0
    step: int = 0
    state_xml: Optional[str] = None
    checkpoint: Optional[Path] = None
    earlier_chunks: dict[str, str] = field(default_factory=dict)


@dataclass
class Layout:
    """Step arithmetic of one production run."""

    step_ps: float
    total_steps: int
    chunk_steps: int
    checkpoint_steps: int
    frame_steps: int
    state_steps: int

    @classmethod
    def of(cls, params: MDParameters) -> "Layout":
        production = params.production
        step_ps = production.timestep_fs / 1000.0

        def steps(ps: float) -> int:
            return int(round(ps / step_ps))

        return cls(
            step_ps=step_ps,
            total_steps=steps(production.duration_ns * 1000.0),
            chunk_steps=steps(production.chunk_ns * 1000.0),
            checkpoint_steps=steps(production.checkpoint_interval_ns * 1000.0),
            frame_steps=steps(production.trajectory_interval_ps),
            state_steps=steps(production.state_data_interval_ps),
        )

    @property
    def chunks(self) -> int:
        return max(1, math.ceil(self.total_steps / self.chunk_steps))

    @property
    def frames(self) -> int:
        return self.total_steps // self.frame_steps

    def chunk_end(self, index: int) -> int:
        return min(self.total_steps, (index + 1) * self.chunk_steps)


def viewing_stride(frames: int, atoms: int, max_frames: int, max_decoded_mb: float) -> int:
    """The smallest stride that keeps the playback copy under both browser limits."""
    by_frames = math.ceil(frames / max_frames)
    by_memory = math.ceil(frames * atoms * BYTES_PER_DECODED_ATOM_FRAME / (max_decoded_mb * 2**20))
    return max(1, by_frames, by_memory)


def _selection(topology, solute: list[int], kind: str) -> list[int]:
    if kind == "all":
        return list(range(topology.getNumAtoms()))
    if kind == "solute_and_ions":
        return sorted(set(solute) | set(ion_indices(topology)))
    return list(solute)


def _subset_topology(topology, positions, keep: list[int]):
    if len(keep) == topology.getNumAtoms():
        return topology
    kept = set(keep)
    modeller = Modeller(topology, positions)
    modeller.delete([atom for atom in modeller.topology.atoms() if atom.index not in kept])
    return modeller.topology


class _FrameWriter:
    """Writes the selected atoms of each frame to the current chunk's XTCFile."""

    def __init__(self, interval: int, indices: np.ndarray, wrap: bool):
        self._interval = interval
        self._indices = indices
        self._wrap = wrap
        self.xtc: Optional[XTCFile] = None

    def describeNextReport(self, simulation: Simulation):
        steps = self._interval - simulation.currentStep % self._interval
        return {"steps": steps, "periodic": self._wrap, "include": ["positions"]}

    def report(self, simulation: Simulation, state: openmm.State) -> None:
        positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)[self._indices]
        self.xtc.writeModel(positions * unit.nanometer, periodicBoxVectors=state.getPeriodicBoxVectors())


class _Progress:
    """Progress every ``interval`` steps; the latest frame for peeking every ``peek_interval``."""

    def __init__(self, interval: int, peek_interval: int, on_step: Callable[[Simulation, openmm.State], None],
                 write_peek: Callable[[openmm.State], None]):
        self._interval = max(1, interval)
        self._peek_interval = max(1, peek_interval)
        self._on_step = on_step
        self._write_peek = write_peek
        self._since_peek = 0

    def describeNextReport(self, simulation: Simulation):
        steps = self._interval - simulation.currentStep % self._interval
        return {"steps": steps, "periodic": False, "include": ["positions", "energy"]}

    def report(self, simulation: Simulation, state: openmm.State) -> None:
        self._on_step(simulation, state)
        self._since_peek += self._interval
        if self._since_peek >= self._peek_interval:
            self._since_peek = 0
            self._write_peek(state)


def _write_atomic(path: Path, data: str | bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    if isinstance(data, bytes):
        temporary.write_bytes(data)
    else:
        temporary.write_text(data)
    os.replace(temporary, path)


def _engine_file(checkpoint: Path) -> Path:
    return checkpoint.with_name(checkpoint.name + CHECKPOINT_ENGINE_SUFFIX)


def save_checkpoint(simulation: Simulation, path: Path, engine: str) -> None:
    """A binary checkpoint, then the engine that wrote it.

    The old engine record goes first, so a crash in between leaves a checkpoint
    with no record (not loaded) rather than one under another engine's name.
    """
    _engine_file(path).unlink(missing_ok=True)
    simulation.saveCheckpoint(str(path.with_suffix(path.suffix + ".tmp")))
    os.replace(path.with_suffix(path.suffix + ".tmp"), path)
    _write_atomic(_engine_file(path), engine)


def checkpoint_engine(path: Path) -> Optional[str]:
    """The engine that wrote a binary checkpoint; None for one written before engines were recorded."""
    record = _engine_file(path)
    return record.read_text().strip() if record.exists() else None


def truncate_chunk(xtc_path: Path, log_path: Path, last_step: int) -> int:
    """Drop frames and log rows written after ``last_step`` (the checkpoint a run resumes from).

    Frames keep their original steps and times. Returns the frames kept. Used
    when a process restart resumes inside a chunk.
    """
    from mdtraj.formats import XTCTrajectoryFile

    kept = 0
    if xtc_path.exists():
        with XTCTrajectoryFile(str(xtc_path)) as handle:
            xyz, times, steps, box = handle.read()
        keep = np.asarray(steps) <= last_step
        kept = int(keep.sum())
        xtc_path.unlink()
        if kept:
            with XTCTrajectoryFile(str(xtc_path), "w") as handle:
                handle.write(xyz[keep], time=times[keep], step=steps[keep], box=box[keep])
    if log_path.exists():
        lines = log_path.read_text().splitlines()
        header, rows = lines[:1], lines[1:]
        rows = [row for row in rows if row and int(row.split(",")[0]) <= last_step]
        log_path.write_text("\n".join(header + rows) + "\n")
    return kept


def xtc_steps(path: Path) -> list[int]:
    from mdtraj.formats import XTCTrajectoryFile

    with XTCTrajectoryFile(str(path)) as handle:
        _, _, steps, _ = handle.read()
    return [int(s) for s in steps]


def _fetch(url: str, path: Path) -> None:
    with httpx.stream("GET", url, timeout=httpx.Timeout(60.0, read=600.0)) as response:
        response.raise_for_status()
        with open(path, "wb") as handle:
            for chunk in response.iter_bytes(1 << 20):
                handle.write(chunk)


def build_viewing(workdir: Path, chunk_paths: list[Path], params: MDParameters, total_frames: int,
                  imaged: bool) -> dict[str, Any]:
    """The playback copy: imaged, superposed, the viewing atoms, strided under the browser limits."""
    import mdtraj

    topology_path = workdir / PRODUCTION_FILES["topology"]
    reference = mdtraj.load(str(topology_path))
    top = reference.topology
    if params.viewing.atoms == "solute":
        view = np.array([a.index for a in top.atoms
                         if a.residue.name not in WATER_RESIDUES and a.residue.name not in SOLVENT_IONS])
    else:
        view = np.arange(top.n_atoms)
    stride = viewing_stride(total_frames, len(view), params.viewing.max_frames, params.viewing.max_decoded_mb)
    # Frames of the whole system are wrapped into the box, molecule by molecule;
    # put the solvent back around the protein. Solute-only frames are unwrapped.
    periodic = imaged and reference.unitcell_vectors is not None
    pieces = []
    offset = 0
    for path in chunk_paths:
        chunk = mdtraj.load(str(path), top=top)
        keep = [i for i in range(chunk.n_frames) if (offset + i) % stride == 0]
        offset += chunk.n_frames
        if not keep:
            continue
        chunk = chunk[keep]
        if periodic:
            chunk = chunk.image_molecules(inplace=False)
        pieces.append(chunk.atom_slice(view))
    if not pieces:
        raise ValueError("no frames to build the viewing trajectory from")
    viewing = mdtraj.join(pieces, check_topology=False) if len(pieces) > 1 else pieces[0]
    if params.viewing.superpose != "none":
        selection = "backbone" if params.viewing.superpose == "backbone" else "name CA"
        atoms = viewing.topology.select(selection)
        if len(atoms):
            viewing.superpose(viewing, frame=0, atom_indices=atoms)
    viewing.save_xtc(str(workdir / PRODUCTION_FILES["viewing"]))
    viewing[0].save_pdb(str(workdir / PRODUCTION_FILES["viewing_topology"]))
    return {"viewing_frames": viewing.n_frames, "viewing_stride": stride, "viewing_atoms": int(len(view))}


def run_mdsm(
    system_pdb: str,
    state_xml: str,
    params: MDParameters,
    seed: int,
    workdir: Path,
    update: Callable[[dict], None],
    warn: Callable[[dict[str, str]], None],
    should_stop: Callable[[], bool] = lambda: False,
    max_trajectory_bytes: Optional[int] = None,
    allow_cpu_long_run: bool = False,
    resume: Optional[ResumePoint] = None,
    on_checkpoint: Callable[[dict[str, Any]], None] = lambda point: None,
    on_chunk: Callable[[dict[str, Any]], None] = lambda chunk: None,
    ligands_sdf: Optional[str] = None,
) -> dict[str, Any]:
    """Run (or resume) one MDsm. Returns the result fields; chunks are reported through ``on_chunk``."""
    resume = resume or ResumePoint()
    production = params.production
    layout = Layout.of(params)
    update({"phase": "prep", "fraction": 0.0})
    prepared = load_prepared(system_pdb, params, seed, barostat=production.ensemble == "NPT", ligands_sdf=ligands_sdf)
    selected = np.asarray(_selection(prepared.topology, prepared.solute_indices, production.trajectory_atoms))
    wrap = production.trajectory_atoms == "all" and prepared.periodic
    estimated = layout.frames * len(selected) * XTC_BYTES_PER_ATOM_FRAME
    if max_trajectory_bytes and estimated > max_trajectory_bytes:
        raise ValueError(
            f"The trajectory would be about {estimated / 2**20:.0f} MB ({layout.frames} frames x {len(selected)} atoms), "
            f"over the {max_trajectory_bytes / 2**20:.0f} MB this session can store. Raise trajectory_interval_ps, "
            "record fewer atoms (parameters.production.trajectory_atoms 'solute'), or shorten the run."
        )

    temperature = params.integrator.temperature_k * unit.kelvin
    friction = params.integrator.friction_per_ps / unit.picosecond
    start_state = XmlSerializer.deserialize(resume.state_xml or state_xml)

    def make(platform: openmm.Platform, properties: dict[str, str], engine: str) -> Simulation:
        system = prepared.system
        new_integrator = LangevinMiddleIntegrator
        if engine == engines.CUPOTENTIAL:
            system, new_integrator = engines.convert(prepared.system), engines.integrator
        integrator = new_integrator(temperature, friction, production.timestep_fs * unit.femtoseconds)
        # A resumed run must not replay the same random forces from the same seed.
        integrator.setRandomNumberSeed((seed + resume.step) % (2**31 - 1) or 1)
        simulation = Simulation(prepared.topology, system, integrator, platform, properties)
        # Coordinates, velocities and box only. An MDeq's state carries the
        # restraint strengths its stages ended on, which are not this run's:
        # production sets its own below, and leaves them at 0 when it has none.
        if prepared.periodic:
            simulation.context.setPeriodicBoxVectors(*start_state.getPeriodicBoxVectors())
        simulation.context.setPositions(start_state.getPositions())
        simulation.context.setVelocities(start_state.getVelocities())
        for kind, parameter in RESTRAINT_PARAMETER.items():
            if any(f.getName() == f"restraint_{kind}" for f in prepared.system.getForces()):
                strength = production.restraint_k_kj_mol_nm2 if production.restraint == kind else 0.0
                simulation.context.setParameter(parameter, strength)
        return simulation

    choice = build_simulation(make, list(params.platform.preference), params.platform.precision,
                              params.platform.engine, engines.ineligible(params))
    for warning in choice.warnings:
        warn(warning)
    adopt(prepared, choice)
    simulation = choice.simulation
    if resume.checkpoint is not None and resume.checkpoint.exists():
        written_by = checkpoint_engine(resume.checkpoint)
        if written_by != choice.engine:
            warn({"code": "checkpoint_not_loaded", "message": (
                f"Resumed from the portable state instead: the binary checkpoint was written by "
                f"{written_by or 'an engine it does not record'}, and this run is on {choice.engine}.")})
        else:
            try:
                simulation.loadCheckpoint(str(resume.checkpoint))
            except Exception as exc:  # another platform or build: the portable state above stands
                warn({"code": "checkpoint_not_loaded", "message": f"Resumed from the portable state instead: {exc}"})
    simulation.currentStep = resume.step
    simulation.context.setTime(resume.step * layout.step_ps)
    if prepared.barostat_index is not None:
        simulation.context.setParameter(openmm.MonteCarloBarostat.Temperature(), params.integrator.temperature_k)

    selection_topology = _subset_topology(prepared.topology, prepared.positions, selected.tolist())
    topology_path = workdir / PRODUCTION_FILES["topology"]
    if not topology_path.exists():
        state = simulation.context.getState(getPositions=True, enforcePeriodicBox=wrap)
        selection_topology.setPeriodicBoxVectors(state.getPeriodicBoxVectors() if prepared.periodic else None)
        with open(topology_path, "w") as handle:
            PDBFile.writeFile(selection_topology, state.getPositions(asNumpy=True)[selected], handle)
    solute = np.asarray(prepared.solute_indices)
    hydration_spec = None
    if production.hydration.enabled:
        if production.trajectory_atoms != "all":
            raise ValueError(
                "A hydration analysis reads the water, so it needs "
                "production.trajectory_atoms 'all'; this run records "
                f"'{production.trajectory_atoms}'."
            )
        if production.restraint == "none":
            warn({"code": "hydration_unrestrained", "message": (
                "Hydration sites are being clustered from a run with no restraint. The "
                "pocket is free to change shape, and a site is then an average over "
                "shapes rather than a place water sits; set production.restraint.")})
        start_nm = start_state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        # center_nm is in system.pdb's frame, which is wrapped; the run is not.
        center, shift = carry_center(
            np.asarray(production.hydration.center_nm, dtype=float),
            np.asarray(prepared.positions.value_in_unit(unit.nanometer), dtype=float),
            start_nm, solute, production.hydration.radius_nm,
        )
        hydration_spec = build_hydration_spec(
            selection_topology,
            start_nm[selected],
            center,
            production.hydration.radius_nm,
            residue_map=prepared.residue_map,
        )
        hydration_spec.frame_shift = shift
    pocket = None
    if prepared.ligands:
        # Against where the production run starts: the end of the equilibration.
        start = start_state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        ligand_atoms = [i for ligand in prepared.ligands for i in ligand.atom_indices]
        full = pocket_fit(prepared.topology, start, ligand_atoms)
        if set(full.fit) | set(full.ligand) <= set(selected.tolist()):
            position = {int(atom): i for i, atom in enumerate(selected)}
            pocket = PocketFit(fit=np.array([position[i] for i in full.fit]),
                               ligand=np.array([position[i] for i in full.ligand]),
                               reference=start[selected])

    def write_peek(state: openmm.State) -> None:
        write_frame(prepared.solute_topology, _subset(state, solute), workdir / LATEST_FRAME, frame_stamp(state))

    mass = sum(prepared.system.getParticleMass(i).value_in_unit(unit.dalton)
               for i in range(prepared.system.getNumParticles()))
    dof = degrees_of_freedom(prepared.system, choice.engine == engines.CUPOTENTIAL)

    total_ps = layout.total_steps * layout.step_ps
    base = {"platform": choice.platform, "device": choice.device, "engine": choice.engine, "atoms": prepared.atoms,
            "total_ps": total_ps, "chunk_count": layout.chunks}
    md_started = time.monotonic()
    started_step = resume.step
    decided = choice.platform != "CPU" or allow_cpu_long_run

    def on_step(sim: Simulation, state: openmm.State) -> None:
        nonlocal decided
        if should_stop():
            raise JobCancelled()
        simulated_ps = sim.currentStep * layout.step_ps
        elapsed = time.monotonic() - md_started
        run_ps = (sim.currentStep - started_step) * layout.step_ps
        ps_per_second = run_ps / elapsed if elapsed > 0 else 0.0
        eta = (total_ps - simulated_ps) / ps_per_second if ps_per_second else None
        if not decided and elapsed >= CPU_BENCHMARK_S and eta is not None:
            decided = True
            hours = eta / 3600.0
            if hours > params.platform.cpu_long_run_threshold_hours:
                raise CpuLongRunRefused(
                    f"cpu_long_run: on the CPU this run would take about {_duration(eta)} "
                    f"({ps_per_second * 86.4:.0f} ns/day measured on this job), over the "
                    f"{params.platform.cpu_long_run_threshold_hours:g} h limit. Ask the user, then resubmit with "
                    "allow_cpu_long_run=true, or run it where a GPU is available."
                )
        update({**base, "phase": "production", "fraction": min(1.0, simulated_ps / total_ps),
                "simulated_ps": round(simulated_ps, 1), "ns_per_day": round(ps_per_second * 86.4, 1),
                "eta_s": round(eta, 1) if eta is not None else None,
                **live_stats(state, mass, dof, prepared.periodic)})

    progress_steps = max(1, min(int(round(10.0 / layout.step_ps)), layout.total_steps // 200 or 1))
    peek_steps = max(1, int(round(production.peek_frame_interval_ps / layout.step_ps)))
    writer = _FrameWriter(layout.frame_steps, selected, wrap)
    chunk_paths: list[Path] = []
    for index in range(resume.chunk):
        files = chunk_files(index)
        path = workdir / files[chunk_name(index)]
        if not path.exists() and chunk_name(index) in resume.earlier_chunks:
            _fetch(resume.earlier_chunks[chunk_name(index)], path)
        chunk_paths.append(path)

    for index in range(resume.chunk, layout.chunks):
        files = chunk_files(index)
        xtc_path = workdir / files[chunk_name(index)]
        log_path = workdir / files[f"{chunk_name(index)}_log"]
        chunk_start = index * layout.chunk_steps
        end = layout.chunk_end(index)
        mid_chunk = simulation.currentStep > chunk_start
        if mid_chunk:
            truncate_chunk(xtc_path, log_path, simulation.currentStep)
        else:
            for stale in (xtc_path, log_path):
                stale.unlink(missing_ok=True)
        writer.xtc = XTCFile(str(xtc_path), selection_topology, production.timestep_fs * unit.femtoseconds,
                             firstStep=chunk_start + layout.frame_steps, interval=layout.frame_steps,
                             append=mid_chunk and xtc_path.exists())
        simulation.reporters.clear()
        simulation.reporters.append(writer)
        simulation.reporters.append(StateDataReporter(
            str(log_path), layout.state_steps, step=True, time=True, potentialEnergy=True, kineticEnergy=True,
            temperature=True, volume=prepared.periodic, density=prepared.periodic, speed=True,
            append=mid_chunk and log_path.exists(),
        ))
        simulation.reporters.append(_Progress(progress_steps, peek_steps, on_step, write_peek))
        while simulation.currentStep < end:
            if should_stop():
                raise JobCancelled()
            target = min(end, (simulation.currentStep // layout.checkpoint_steps + 1) * layout.checkpoint_steps)
            simulation.step(target - simulation.currentStep)
            save_checkpoint(simulation, workdir / LOCAL_CHECKPOINT, choice.engine)
            state = simulation.context.getState(getPositions=True, getVelocities=True, getParameters=True)
            _write_atomic(workdir / LOCAL_STATE, XmlSerializer.serialize(state))
            on_checkpoint({"chunk": index, "step": simulation.currentStep})
        simulation.reporters.clear()
        state = simulation.context.getState(getPositions=True, getVelocities=True, getParameters=True)
        _write_atomic(workdir / files[f"{chunk_name(index)}_state"], XmlSerializer.serialize(state))
        chunk_paths.append(xtc_path)
        info = {"index": index, "name": chunk_name(index), "end_step": simulation.currentStep,
                "end_time_ps": round(simulation.currentStep * layout.step_ps, 3),
                "frames": (end - chunk_start) // layout.frame_steps}
        if pocket is not None:
            info.update(_chunk_ligand_rmsd(xtc_path, pocket))
            if info["ligand_rmsd_nm_max"] > production.ligand_left_pocket_nm:
                warn({"code": "ligand_left_pocket", "message": (
                    f"In {chunk_name(index)} (to {info['end_time_ps'] / 1000:g} ns) the ligand moved "
                    f"{info['ligand_rmsd_nm_max']:.2f} nm from its starting pose in the pocket, over the "
                    f"{production.ligand_left_pocket_nm:g} nm limit: it may have left the pocket.")})
        on_chunk(info)

    final = simulation.context.getState(getPositions=True, getVelocities=True, getParameters=True, getEnergy=True)
    _write_atomic(workdir / PRODUCTION_FILES["checkpoint"], XmlSerializer.serialize(final))
    if prepared.ligands:
        _write_atomic(workdir / PRODUCTION_FILES["ligands"],
                      to_sdf(prepared.ligands, final.getPositions(asNumpy=True).value_in_unit(unit.nanometer)))
    write_peek(final)
    hydration: dict[str, Any] = {}
    if hydration_spec is not None:
        update({**base, "phase": "hydration", "fraction": 1.0, "simulated_ps": total_ps})
        report = _hydration_report(chunk_paths, hydration_spec, production)
        _write_atomic(workdir / PRODUCTION_FILES["hydration"], json.dumps(report, indent=2))
        hydration = {"hydration_sites": len(report["sites"]), "hydration_frames": report["frames"]}
        deformation = report["site_motion_a"]["deformation_a_max"]
        if deformation is not None and deformation > SITE_DEFORMATION_LIMIT_A:
            warn({"code": "hydration_site_moved", "message": (
                f"The binding site deformed by up to {deformation:.2f} A during the run, over the "
                f"{SITE_DEFORMATION_LIMIT_A:g} A these sites are trustworthy within: hydration sites "
                "stop reproducing between pocket conformations that differ by more than this. "
                "Raise production.restraint_k_kj_mol_nm2.")})
    update({**base, "phase": "viewing", "fraction": 1.0, "simulated_ps": total_ps})
    viewing = build_viewing(workdir, chunk_paths, params, layout.frames, imaged=wrap)
    elapsed = time.monotonic() - md_started
    run_ps = (layout.total_steps - started_step) * layout.step_ps
    update({**base, "phase": "done", "fraction": 1.0, "simulated_ps": total_ps,
            "ns_per_day": round(run_ps / elapsed * 86.4, 1) if elapsed > 0 else None, "eta_s": 0.0,
            **live_stats(final, mass, dof, prepared.periodic)})
    return {
        "atoms": prepared.atoms,
        "trajectory_atoms": int(len(selected)),
        "frames": layout.frames,
        "chunks": layout.chunks,
        **hydration,
        "platform": choice.platform,
        "device": choice.device,
        "engine": choice.engine,
        "forcefield": prepared.forcefield,
        "trajectory_format": "xtc",
        "ligands": [ligand.summary() for ligand in prepared.ligands],
        **viewing,
    }


def _hydration_report(chunk_paths: list[Path], spec, production) -> dict[str, Any]:
    """Cluster the whole run's site water into hydration sites.

    Read at the end, over every chunk, rather than accumulated as each one
    finishes. A resumed run simulated its earlier chunks in another process, so
    an in-memory accumulator would quietly report a hydration map built from
    the tail of the run; ``chunk_paths`` holds all of them by this point, which
    is the same reason ``build_viewing`` reads them here.
    """
    from mdtraj.formats import XTCTrajectoryFile

    accumulator = HydrationAccumulator(spec=spec)
    for path in chunk_paths:
        if not path.exists():
            continue
        with XTCTrajectoryFile(str(path)) as handle:
            xyz, _, _, boxes = handle.read()
        for frame, box in zip(xyz, boxes):
            accumulator.add_frame(np.asarray(frame, dtype=float), np.asarray(box, dtype=float))

    hydration = production.hydration
    sites = accumulator.sites(hydration.cluster_radius_nm, hydration.occupancy_floor)
    # Back into the frame of the system file the caller placed the centre in.
    shift = np.asarray(spec.frame_shift, dtype=float)
    return {
        "frames": accumulator.frames,
        "center_a": [round(float(v) * 10.0, 3) for v in spec.center - shift],
        "frame_shift_a": [round(float(v) * 10.0, 3) for v in shift],
        "radius_a": round(spec.radius_nm * 10.0, 2),
        "cluster_radius_a": round(hydration.cluster_radius_nm * 10.0, 2),
        "occupancy_floor": hydration.occupancy_floor,
        "hbond_distance_a": round(HBOND_DISTANCE_NM * 10.0, 2),
        "hbond_angle_deg": HBOND_ANGLE_DEG,
        "restraint": production.restraint,
        "restraint_k_kj_mol_nm2": production.restraint_k_kj_mol_nm2,
        "site_motion_a": {k.replace("_nm_", "_a_"): (None if v is None else round(v * 10.0, 3))
                          for k, v in accumulator.site_motion().items()},
        "sites": [
            {
                "index": index,
                "center_a": [round(float(v) * 10.0, 3) for v in np.asarray(site["center_nm"]) - shift],
                "occupancy": round(site["occupancy"], 4),
                "frames_occupied": site["frames_occupied"],
                "spread_a": round(site["spread_nm"] * 10.0, 3),
                "hbonds": [{"partner": h["partner"], "fraction": round(h["fraction"], 4)}
                           for h in site["hbonds"]],
            }
            for index, site in enumerate(sites)
        ],
    }


def _chunk_ligand_rmsd(xtc_path: Path, pocket: PocketFit) -> dict[str, float]:
    """Ligand-in-pocket RMSD over one finished chunk (positions in the recorded selection).

    Frames of the whole system are wrapped molecule by molecule, so the ligand
    may sit in another periodic image than the protein: the pocket region is
    small, so every atom of it is brought next to one pocket atom first.
    """
    from mdtraj.formats import XTCTrajectoryFile

    with XTCTrajectoryFile(str(xtc_path)) as handle:
        xyz, _, _, boxes = handle.read()
    atoms = np.concatenate([pocket.fit, pocket.ligand])
    values = []
    for frame, box in zip(xyz, boxes):
        frame = frame.astype(float)
        if np.any(box):
            frame[atoms] = _nearest_images(frame[atoms], frame[pocket.fit[0]], box.astype(float))
        values.append(pocket.rmsd(frame))
    return {"ligand_rmsd_nm_mean": round(float(np.mean(values)), 4),
            "ligand_rmsd_nm_max": round(float(np.max(values)), 4)}


def _duration(seconds: float) -> str:
    hours = seconds / 3600.0
    return f"{hours / 24:.1f} days" if hours >= 48 else f"{hours:.1f} h"
