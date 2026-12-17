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

"""Can a restrained apo run put water where the crystal has it?

Runs inside the md container, because it drives the service's own code against
a real structure. Takes a co-crystal, throws away the ligand and every water,
simulates the empty pocket, and writes the hydration map. Scoring that map
against the crystal waters it never saw is `scripts/hydration_vs_crystal.py`,
on the host, where Biopython is.

    docker exec aevom-md-1 mkdir -p /app/refs
    docker cp assets/bet/references/6SWQ_chainfix.pdb aevom-md-1:/app/refs/
    docker exec -e PYTHONPATH=/app -w /app aevom-md-1 \\
        /opt/conda/bin/python -u bench/hydration_validation.py 6SWQ_chainfix LW5 4.0

4 ns on a GPU is about 7 minutes for a 16k-atom system, 25 for 80k and 50 for
160k, so size the structure before starting: a dimer with its partner chain is
the difference between a coffee and an afternoon.
"""

import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import openmm
from openmm import LangevinMiddleIntegrator, XmlSerializer, unit
from openmm.app import PDBFile

from app.defaults import resolve, resolve_production
from app.prep import prepare
from app.production import run_mdsm

PDB_ID = sys.argv[1] if len(sys.argv) > 1 else "6SWQ_chainfix"
LIGAND = sys.argv[2] if len(sys.argv) > 2 else "LW5"
DURATION_NS = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
CHAIN = sys.argv[4] if len(sys.argv) > 4 else None
OUT = Path("/app/out") / PDB_ID
OUT.mkdir(parents=True, exist_ok=True)

source = Path(f"/app/refs/{PDB_ID}.pdb").read_text()

# The pocket centre, from the ligand the structure was solved with, before it
# goes. One copy of it: 6TL6 is a tetramer with a MUE in every chain, and the
# centroid of all four sits in the middle of the assembly, 30 A from any
# catalytic zinc. A run centred there measures the solvent between the subunits.
ligand_atoms = [line for line in source.splitlines()
                if line.startswith("HETATM") and line[17:20].strip() == LIGAND
                and (CHAIN is None or line[21] == CHAIN)]
if not ligand_atoms:
    raise SystemExit(f"no {LIGAND} in {PDB_ID}" + (f" chain {CHAIN}" if CHAIN else ""))
chains = sorted({line[21] for line in ligand_atoms})
if len(chains) > 1:
    raise SystemExit(
        f"{LIGAND} is in chains {','.join(chains)} of {PDB_ID}. Name one as the "
        f"fourth argument: the centroid of several copies is not a pocket."
    )
center_a = np.array([[float(line[30:38]), float(line[38:46]), float(line[46:54])]
                     for line in ligand_atoms]).mean(axis=0)
print(f"{PDB_ID}: {len(ligand_atoms)} {LIGAND} atoms, centre (A) {np.round(center_a, 2)}", flush=True)

# Apo: protein only. Every heteroatom and every water goes, so nothing the
# crystallographer saw can leak into the answer.
apo = "\n".join(line for line in source.splitlines() if line.startswith(("ATOM", "TER", "END")))
Path(OUT / "apo.pdb").write_text(apo)

params = resolve({"solvent": {"model": "explicit", "explicit": {"padding_nm": 1.0}}})
prepared = prepare(apo, params)
print(f"system: {prepared.atoms} atoms, {prepared.summary['waters']} waters", flush=True)

integrator = LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 2 * unit.femtoseconds)
simulation = openmm.app.Simulation(prepared.topology, prepared.system, integrator,
                                   openmm.Platform.getPlatformByName("CUDA"))
simulation.context.setPositions(prepared.positions)
simulation.minimizeEnergy(maxIterations=1000)
# Equilibrate with the heavy atoms held, so the pocket the map describes is the
# crystal's rather than whatever the force field relaxes it into.
for name in ("restraint_heavy_k", "restraint_backbone_k"):
    try:
        simulation.context.setParameter(name, 1000.0 if name == "restraint_heavy_k" else 0.0)
    except Exception:
        pass
simulation.context.setVelocitiesToTemperature(300 * unit.kelvin)
simulation.step(50000)  # 100 ps
state = simulation.context.getState(getPositions=True, getVelocities=True)
handle = io.StringIO()
PDBFile.writeFile(prepared.topology, state.getPositions(), handle)
system_pdb = handle.getvalue()
(OUT / "system.pdb").write_text(system_pdb)
print("equilibrated", flush=True)

# The centre moved with the protein during equilibration; carry it across by the
# shift of the protein's own heavy atoms, which the restraint kept rigid.
start = np.array(prepared.positions.value_in_unit(unit.nanometer))
now = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
solute = np.array(prepared.solute_indices)
shift = now[solute].mean(axis=0) - start[solute].mean(axis=0)
center_nm = center_a / 10.0 + shift
print(f"centre in system frame (nm): {np.round(center_nm, 3)} (shift {np.round(shift, 4)})", flush=True)

production = resolve_production({
    "solvent": {"model": "explicit"},
    "production": {
        "duration_ns": DURATION_NS, "chunk_ns": DURATION_NS, "checkpoint_interval_ns": DURATION_NS,
        "trajectory_interval_ps": 2.0, "state_data_interval_ps": 20.0,
        "peek_frame_interval_ps": 100.0, "timestep_fs": 2.0,
        "restraint": "heavy_solute", "restraint_k_kj_mol_nm2": 1000.0,
        "hydration": {"enabled": True, "center_nm": [float(v) for v in center_nm], "radius_nm": 0.8},
    },
})

workdir = Path(tempfile.mkdtemp(prefix=f"bet-{PDB_ID}-"))
warnings: list = []
result = run_mdsm(system_pdb, XmlSerializer.serialize(state), production, seed=11, workdir=workdir,
                  update=lambda p: None, warn=lambda w: warnings.append(w))
report = json.loads((workdir / "hydration_sites.json").read_text())
(OUT / "hydration_sites.json").write_text(json.dumps(report))

print(f"\nframes {result.get('frames')} | sites {len(report['sites'])}", flush=True)
print("site_motion_a:", report["site_motion_a"], flush=True)
for w in warnings:
    print("warning:", w["code"], flush=True)
for site in report["sites"][:10]:
    bonds = ", ".join(f"{b['partner']}={b['fraction']:.2f}" for b in site["hbonds"][:3])
    print(f"  {site['index']:>3} occ {site['occupancy']:.2f}  {bonds}", flush=True)
print("WROTE", OUT, flush=True)
