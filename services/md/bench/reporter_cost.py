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

"""Cost of writing a trajectory every 1 ps, on the DHFR explicit-solvent system.

Runs 1 ns of NPT per case (no reporter; DCD and XTC, each for all atoms and
for the protein only) and records ns/day and bytes per frame. Uses the DHFR
system that ships with OpenMM's own benchmark suite.
"""

import argparse
import gc

import mdtraj
from openmm import LangevinMiddleIntegrator, MonteCarloBarostat, unit
from openmm.app import (
    DCDReporter,
    ForceField,
    HBonds,
    PDBFile,
    PME,
    Simulation,
    XTCReporter,
)

from common import OUT, Timer, device_name, ns_per_day, platform_and_properties, write_result

DHFR = "/opt/conda/share/openmm/examples/benchmarks/5dfr_solv-cube_equil.pdb"
TIMESTEP = 4.0 * unit.femtoseconds
REPORT_STEPS = 250  # 1 ps at 4 fs


def build(platform_name: str) -> Simulation:
    pdb = PDBFile(DHFR)
    forcefield = ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
    system = forcefield.createSystem(
        pdb.topology,
        nonbondedMethod=PME,
        nonbondedCutoff=0.9 * unit.nanometer,
        ewaldErrorTolerance=0.0005,
        constraints=HBonds,
        rigidWater=True,
        hydrogenMass=1.5 * unit.amu,
    )
    system.addForce(MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25))
    integrator = LangevinMiddleIntegrator(300.0 * unit.kelvin, 1.0 / unit.picosecond, TIMESTEP)
    platform, properties = platform_and_properties(platform_name)
    simulation = Simulation(pdb.topology, system, integrator, platform, properties)
    simulation.context.setPositions(pdb.positions)
    simulation.minimizeEnergy(maxIterations=500)
    simulation.context.setVelocitiesToTemperature(300.0 * unit.kelvin)
    simulation.step(2500)  # warm up kernels and the barostat
    return simulation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", default="CUDA")
    parser.add_argument("--ns", type=float, default=1.0)
    parser.add_argument("--cases", default="none,dcd_all,xtc_all,dcd_protein,xtc_protein",
                        help="comma-separated subset, in run order (repeats allowed)")
    parser.add_argument("--tag", default="", help="suffix for the result file")
    args = parser.parse_args()

    steps = int(round(args.ns * 1000 / TIMESTEP.value_in_unit(unit.picosecond)))
    simulation = build(args.platform)
    topology = simulation.topology
    protein = mdtraj.Topology.from_openmm(topology).select("protein").tolist()
    PDBFile.writeFile(topology, simulation.context.getState(getPositions=True).getPositions(),
                      str(OUT / "dhfr_system.pdb"))

    available = {
        "none": (None, None),
        "dcd_all": (DCDReporter, None),
        "xtc_all": (XTCReporter, None),
        "dcd_protein": (DCDReporter, protein),
        "xtc_protein": (XTCReporter, protein),
    }
    cases = [(name, *available[name]) for name in args.cases.split(",")]
    results = []
    for name, reporter_cls, subset in cases:
        path = None
        if reporter_cls is not None:
            path = OUT / f"dhfr_{name}.{'dcd' if reporter_cls is DCDReporter else 'xtc'}"
            if path.exists():
                path.unlink()
            simulation.reporters.append(reporter_cls(str(path), REPORT_STEPS, atomSubset=subset))
        with Timer() as timer:
            simulation.step(steps)
            simulation.context.getState(getEnergy=True)  # wait for the GPU to finish
        # Reporters close their files only when garbage collected.
        simulation.reporters.clear()
        gc.collect()
        frames = steps // REPORT_STEPS if reporter_cls is not None else 0
        size = path.stat().st_size if path is not None else 0
        results.append({
            "case": name,
            "atoms_written": (len(subset) if subset is not None else topology.getNumAtoms()) if frames else 0,
            "frames": frames,
            "seconds": round(timer.seconds, 2),
            "ns_per_day": round(ns_per_day(steps, TIMESTEP, timer.seconds), 1),
            "file_bytes": size,
            "bytes_per_frame": round(size / frames) if frames else 0,
        })
        print(results[-1], flush=True)

    write_result(f"reporter_cost_{args.platform}{args.tag}", {
        "system": "DHFR, amber14 + TIP3P-FB, PME 0.9 nm, HMR 1.5 amu, 4 fs, NPT",
        "atoms": topology.getNumAtoms(),
        "protein_atoms": len(protein),
        "device": device_name(simulation.context),
        "simulated_ns_per_case": args.ns,
        "report_interval_ps": 1.0,
        "cases": results,
    })


if __name__ == "__main__":
    main()
