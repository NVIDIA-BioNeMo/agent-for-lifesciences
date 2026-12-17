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

"""Docked poses as SDF: the full molecule (all hydrogens, bond orders) at the docked coordinates.

Vina's PDBQT keeps only polar hydrogens and no bond orders, which is enough to
score a pose but not to simulate it. Meeko's PDBQT carries the SMILES and atom
map of the molecule it was prepared from, so Meeko can rebuild the whole
molecule at the pose; when the PDBQT did not come from Meeko, the bond orders
come from the input SDF as a template and the hydrogens are added at the pose.
"""

import logging
from typing import Optional

from rdkit import Chem
from rdkit.Chem import AllChem

logger = logging.getLogger(__name__)


def _strip_flex_section(pdbqt: str) -> str:
    """Keep only ligand lines, stopping before any flexible-residue BEGIN_RES block."""
    out: list[str] = []
    for line in pdbqt.splitlines():
        if line.startswith("BEGIN_RES"):
            break
        out.append(line)
    return "\n".join(out)


def _from_meeko(pdbqt: str) -> Optional[Chem.Mol]:
    from meeko import PDBQTMolecule, RDKitMolCreate

    ligand_only = _strip_flex_section(pdbqt)
    mols = RDKitMolCreate.from_pdbqt_mol(PDBQTMolecule(ligand_only, skip_typing=True))
    mol = mols[0] if mols else None
    if mol is None:
        return None
    # The first conformer is this model's pose.
    keep = mol.GetConformer(0)
    single = Chem.Mol(mol)
    single.RemoveAllConformers()
    single.AddConformer(Chem.Conformer(keep), assignId=True)
    return single


def _pdbqt_heavy_atoms_as_pdb(pdbqt: str) -> str:
    lines = []
    for line in pdbqt.splitlines():
        if line.startswith("BEGIN_RES"):
            break
        if not line.startswith(("ATOM", "HETATM")):
            continue
        atom_type = line[77:79].strip()
        if atom_type in ("H", "HD", "HS", "W"):
            continue
        element = {"A": "C", "OA": "O", "NA": "N", "SA": "S", "HD": "H"}.get(atom_type, atom_type)
        lines.append(f"{line[:66]:<66}          {element:>2}")
    return "\n".join(lines + ["END"])


def _from_template(pdbqt: str, template_sdf: str) -> Optional[Chem.Mol]:
    template = Chem.MolFromMolBlock(template_sdf, removeHs=True)
    pose = Chem.MolFromPDBBlock(_pdbqt_heavy_atoms_as_pdb(pdbqt), removeHs=True, proximityBonding=True)
    if template is None or pose is None:
        return None
    mol = AllChem.AssignBondOrdersFromTemplate(template, pose)
    return Chem.AddHs(mol, addCoords=True)


def pose_to_sdf(pdbqt: str, template_sdf: str) -> Optional[str]:
    """The pose as an SDF block with every hydrogen and the input's bond orders, or None if it cannot be rebuilt."""
    for method in (lambda: _from_meeko(pdbqt), lambda: _from_template(pdbqt, template_sdf)):
        try:
            mol = method()
        except Exception as exc:  # the other route may still work
            logger.info("Pose to SDF route failed: %s", exc)
            mol = None
        if mol is not None and mol.GetNumAtoms() > 0:
            return Chem.MolToMolBlock(mol)
    return None


def add_pose_sdfs(result: dict, template_sdf: str) -> dict:
    """Give every pose of a docking result its SDF (``None`` where it could not be rebuilt).

    When microstate enumeration ran, each pose carries its own ``_state_sdf``
    matching that protonation/tautomer state; otherwise ``template_sdf`` is used.
    """
    for pose in result.get("poses") or []:
        pose_template = pose.pop("_state_sdf", None) or template_sdf
        pose["sdf"] = pose_to_sdf(pose.get("pdbqt") or "", pose_template)
    return result
