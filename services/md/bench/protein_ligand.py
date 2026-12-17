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

"""T4 lysozyme L99A with benzene (181L), prepared and run in explicit solvent.

Exercises the whole protein-ligand library stack: PDBFixer for the protein,
RDKit bond-order assignment for the crystal ligand, openmmforcefields'
SystemGenerator with OpenFF Sage for the ligand, and Modeller.addSolvent for
the dodecahedral water box and ions.
"""

import argparse
import urllib.request

from openff.toolkit import Molecule
from openmm import LangevinMiddleIntegrator, MonteCarloBarostat, unit
from openmm.app import HBonds, Modeller, PDBFile, PME, Simulation
from openmmforcefields.generators import SystemGenerator
from pdbfixer import PDBFixer
from rdkit import Chem
from rdkit.Chem import AllChem

from common import OUT, Timer, device_name, ns_per_day, platform_and_properties, write_result

PDB_ID = "181L"
LIGAND_RESNAME = "BNZ"
LIGAND_SMILES = "c1ccccc1"
SMALL_MOLECULE_FF = "openff-2.2.0"
TIMESTEP = 4.0 * unit.femtoseconds


def crystal_ligand(pdb_path: str) -> Molecule:
    """The first copy of the ligand, with bond orders from SMILES and added hydrogens."""
    complex_mol = Chem.MolFromPDBFile(pdb_path, removeHs=False, sanitize=False)
    by_residue = Chem.SplitMolByPDBResidues(complex_mol)
    copies = Chem.GetMolFrags(by_residue[LIGAND_RESNAME], asMols=True, sanitizeFrags=False)
    template = Chem.MolFromSmiles(LIGAND_SMILES)
    ligand = AllChem.AssignBondOrdersFromTemplate(template, copies[0])
    ligand = Chem.AddHs(ligand, addCoords=True)
    return Molecule.from_rdkit(ligand, allow_undefined_stereo=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", default="CUDA")
    parser.add_argument("--steps", type=int, default=25000)
    args = parser.parse_args()

    pdb_path = str(OUT / f"{PDB_ID}.pdb")
    urllib.request.urlretrieve(f"https://files.rcsb.org/download/{PDB_ID}.pdb", pdb_path)

    timings = {}
    with Timer() as t:
        ligand = crystal_ligand(pdb_path)
        fixer = PDBFixer(filename=pdb_path)
        fixer.removeHeterogens(keepWater=False)
        fixer.findMissingResidues()
        fixer.missingResidues = {}
        fixer.findNonstandardResidues()
        fixer.replaceNonstandardResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(7.4)
    timings["fix_protein_and_ligand"] = t.seconds

    generator = SystemGenerator(
        forcefields=["amber14-all.xml", "amber14/tip3pfb.xml"],
        small_molecule_forcefield=SMALL_MOLECULE_FF,
        molecules=[ligand],
        forcefield_kwargs={"constraints": HBonds, "rigidWater": True, "hydrogenMass": 1.5 * unit.amu},
        periodic_forcefield_kwargs={
            "nonbondedMethod": PME,
            "nonbondedCutoff": 0.9 * unit.nanometer,
            "ewaldErrorTolerance": 0.0005,
        },
        barostat=MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25),
    )

    modeller = Modeller(fixer.topology, fixer.positions)
    modeller.add(ligand.to_topology().to_openmm(), ligand.conformers[0].to_openmm())
    with Timer() as t:
        modeller.addSolvent(
            generator.forcefield,
            model="tip3p",
            padding=1.0 * unit.nanometer,
            boxShape="dodecahedron",
            ionicStrength=0.15 * unit.molar,
            neutralize=True,
        )
    timings["solvate"] = t.seconds

    with Timer() as t:
        system = generator.create_system(modeller.topology, molecules=[ligand])
    timings["create_system_incl_ligand_charges"] = t.seconds

    integrator = LangevinMiddleIntegrator(300.0 * unit.kelvin, 1.0 / unit.picosecond, TIMESTEP)
    platform, properties = platform_and_properties(args.platform)
    simulation = Simulation(modeller.topology, system, integrator, platform, properties)
    simulation.context.setPositions(modeller.positions)
    with Timer() as t:
        simulation.minimizeEnergy(tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer)
    timings["minimize"] = t.seconds
    PDBFile.writeFile(modeller.topology, simulation.context.getState(getPositions=True).getPositions(),
                      str(OUT / f"181l_{args.platform}_solvated.pdb"))

    # Straight from minimization to 4 fs NPT can blow up (it did on CPU), so
    # warm up at 1 fs and 2 fs first, as the MDeq protocol will.
    simulation.context.setVelocitiesToTemperature(300.0 * unit.kelvin)
    for step_fs, steps in ((1.0, 5000), (2.0, 5000)):
        integrator.setStepSize(step_fs * unit.femtoseconds)
        simulation.step(steps)
    integrator.setStepSize(TIMESTEP)
    simulation.step(500)
    with Timer() as t:
        simulation.step(args.steps)
        simulation.context.getState(getEnergy=True)

    residues = list(modeller.topology.residues())
    write_result(f"protein_ligand_{args.platform}", {
        "system": f"{PDB_ID} + benzene, amber14 + TIP3P-FB + {SMALL_MOLECULE_FF}, "
                  "dodecahedron 1.0 nm padding, 0.15 M NaCl, PME 0.9 nm, HMR, 4 fs, NPT",
        "atoms": modeller.topology.getNumAtoms(),
        "waters": sum(r.name == "HOH" for r in residues),
        "ions": sum(r.name in ("NA", "CL") for r in residues),
        "device": device_name(simulation.context),
        "timings_seconds": {k: round(v, 2) for k, v in timings.items()},
        "md_steps": args.steps,
        "ns_per_day": round(ns_per_day(args.steps, TIMESTEP, t.seconds), 1),
    })


if __name__ == "__main__":
    main()
