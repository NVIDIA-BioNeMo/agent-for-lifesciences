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

"""The proposed Stage 1 job, end to end: ubiquitin (1UBQ) in implicit solvent.

PDBFixer prepares the crystal structure, then the job minimizes and runs a
short NVT equilibration (implicit solvent has no NPT), writing a DCD frame
every 1 ps. The topology PDB and DCD it writes are the Stage 1 trajectory
fixture and the Spike C test data.
"""

import argparse

from openmm import LangevinMiddleIntegrator, unit
from openmm.app import DCDReporter, ForceField, HBonds, NoCutoff, PDBFile, Simulation, StateDataReporter
from pdbfixer import PDBFixer

from common import OUT, Timer, device_name, ns_per_day, platform_and_properties, write_result

TIMESTEP = 4.0 * unit.femtoseconds
SALT_MOLAR = 0.15
SOLVENT_DIELECTRIC = 78.5
TEMPERATURE_K = 300.0


def debye_kappa(salt_molar: float, solvent_dielectric: float, temperature_k: float) -> unit.Quantity:
    """Salt screening for ForceField-built GB, which takes kappa, not a concentration.

    Same expression OpenMM's AmberPrmtopFile uses for implicitSolventSaltConc.
    """
    per_angstrom = 50.33355 * (salt_molar / solvent_dielectric / temperature_k) ** 0.5
    return per_angstrom / unit.angstrom


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", default="CUDA")
    parser.add_argument("--nvt-ps", type=float, default=100.0)
    args = parser.parse_args()

    with Timer() as prep:
        fixer = PDBFixer(pdbid="1UBQ")
        fixer.removeHeterogens(keepWater=False)
        fixer.findMissingResidues()
        fixer.missingResidues = {}
        fixer.findNonstandardResidues()
        fixer.replaceNonstandardResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(7.4)
        forcefield = ForceField("amber14-all.xml", "implicit/gbn2.xml")
        system = forcefield.createSystem(
            fixer.topology,
            nonbondedMethod=NoCutoff,
            constraints=HBonds,
            hydrogenMass=1.5 * unit.amu,
            implicitSolventKappa=debye_kappa(SALT_MOLAR, SOLVENT_DIELECTRIC, TEMPERATURE_K),
        )

    integrator = LangevinMiddleIntegrator(TEMPERATURE_K * unit.kelvin, 1.0 / unit.picosecond, TIMESTEP)
    platform, properties = platform_and_properties(args.platform)
    simulation = Simulation(fixer.topology, system, integrator, platform, properties)
    simulation.context.setPositions(fixer.positions)

    tag = f"ubq_{args.platform}"
    with Timer() as minimize:
        simulation.minimizeEnergy(tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer)
    PDBFile.writeFile(fixer.topology, simulation.context.getState(getPositions=True).getPositions(),
                      str(OUT / f"{tag}_topology.pdb"))

    steps = int(round(args.nvt_ps / TIMESTEP.value_in_unit(unit.picosecond)))
    simulation.context.setVelocitiesToTemperature(300.0 * unit.kelvin)
    simulation.reporters.append(DCDReporter(str(OUT / f"{tag}_nvt.dcd"), 250))
    simulation.reporters.append(StateDataReporter(
        str(OUT / f"{tag}_state.csv"), 2500, step=True, time=True, potentialEnergy=True,
        temperature=True, speed=True,
    ))
    with Timer() as nvt:
        simulation.step(steps)
        simulation.context.getState(getEnergy=True)

    write_result(tag, {
        "system": "1UBQ, amber14 + GBn2 (0.15 M), NoCutoff, HMR 1.5 amu, 4 fs, NVT 300 K",
        "atoms": fixer.topology.getNumAtoms(),
        "device": device_name(simulation.context),
        "prep_seconds": round(prep.seconds, 2),
        "minimize_seconds": round(minimize.seconds, 2),
        "nvt_ps": args.nvt_ps,
        "nvt_seconds": round(nvt.seconds, 2),
        "nvt_ns_per_day": round(ns_per_day(steps, TIMESTEP, nvt.seconds), 1),
        "frames": steps // 250,
        "dcd_bytes": (OUT / f"{tag}_nvt.dcd").stat().st_size,
    })


if __name__ == "__main__":
    main()
