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

"""Docked poses come back as whole molecules: all hydrogens, the input's bond orders, the pose's coordinates."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from app.poses import add_pose_sdfs, pose_to_sdf
from app.preparation import prepare_ligand

IMATINIB = "Cc1ccc(NC(=O)c2ccc(C[NH+]3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"


def _input_sdf(smiles: str) -> str:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    return Chem.MolToMolBlock(mol)


def _heavy_coords_from_pdbqt(pdbqt: str) -> np.ndarray:
    rows = [line for line in pdbqt.splitlines() if line.startswith(("ATOM", "HETATM"))
            and line[77:79].strip() not in ("H", "HD", "HS")]
    return np.array([[float(r[30:38]), float(r[38:46]), float(r[46:54])] for r in rows])


def _check(sdf: str, source: str, pdbqt: str) -> None:
    pose = Chem.MolFromMolBlock(sdf, removeHs=False)
    reference = Chem.MolFromMolBlock(source, removeHs=False)
    assert Chem.MolToInchiKey(pose) == Chem.MolToInchiKey(reference)
    assert pose.GetNumAtoms() == reference.GetNumAtoms()  # every hydrogen, not only the polar ones
    assert Chem.GetFormalCharge(pose) == Chem.GetFormalCharge(reference)
    heavy = np.array([list(pose.GetConformer().GetAtomPosition(a.GetIdx()))
                      for a in pose.GetAtoms() if a.GetAtomicNum() > 1])
    expected = _heavy_coords_from_pdbqt(pdbqt)
    # The same set of heavy-atom positions (atom order may differ).
    distances = np.linalg.norm(heavy[:, None, :] - expected[None, :, :], axis=-1)
    assert distances.min(axis=1).max() < 0.01


def test_a_meeko_pose_is_rebuilt_with_all_hydrogens_and_bond_orders():
    source = _input_sdf(IMATINIB)
    pdbqt, _, _, error = prepare_ligand(sdf_content=source, add_hydrogens=True)
    assert error is None and "REMARK SMILES" in pdbqt
    _check(pose_to_sdf(pdbqt, source), source, pdbqt)


def test_without_meeko_remarks_the_input_sdf_is_the_template():
    source = _input_sdf("c1ccccc1C(=O)O")
    pdbqt, _, _, _ = prepare_ligand(sdf_content=source, add_hydrogens=True)
    bare = "\n".join(line for line in pdbqt.splitlines() if not line.startswith("REMARK"))
    _check(pose_to_sdf(bare, source), source, pdbqt)


def test_every_pose_of_a_result_gets_its_sdf():
    source = _input_sdf("CCO")
    pdbqt, _, _, _ = prepare_ligand(sdf_content=source, add_hydrogens=True)
    result = add_pose_sdfs({"success": True, "poses": [{"pdbqt": pdbqt}, {"pdbqt": "garbage"}]}, source)
    assert result["poses"][0]["sdf"] and result["poses"][1]["sdf"] is None


def test_prepare_ligand_ionizes_smiles_at_ph74_by_default():
    """SMILES inputs should be ionized at pH 7.4 by default (carboxylic acid deprotonated)."""
    pdbqt, _, _, error = prepare_ligand(smiles="c1ccccc1C(=O)O", ph=7.4)
    assert error is None and pdbqt is not None
    # Deprotonated benzoate in Meeko REMARK SMILES carries [O-]
    smiles_remarks = [ln for ln in pdbqt.splitlines() if ln.startswith("REMARK SMILES ")]
    assert smiles_remarks and "[O-]" in smiles_remarks[0], smiles_remarks
