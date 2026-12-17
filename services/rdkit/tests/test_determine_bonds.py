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

"""rdDetermineBonds is in the image.

RDKit builds it only with RDK_BUILD_XYZ2MOL_SUPPORT=ON, which is off by default,
so dropping the flag from the Dockerfile removes the module without failing the
build. It is how a ligand read from coordinates (a PDB residue without bond
orders) gets its chemistry from RDKit instead of from a guess; pyexec inherits it
from this image.
"""

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds


def xyz_of(smiles: str) -> str:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    AllChem.MMFFOptimizeMolecule(mol)
    return Chem.MolToXYZBlock(mol)


@pytest.mark.parametrize("smiles", [
    "NCCc1ccccc1",                              # aromatic ring
    "CNC(=O)Cc1ccc(C#N)cc1",                    # amide and nitrile
    "Cc1c[nH]cn1",                              # tautomer fixed by where the hydrogen is
])
def test_bonds_and_orders_come_back_from_coordinates(smiles):
    mol = Chem.MolFromXYZBlock(xyz_of(smiles))
    rdDetermineBonds.DetermineBonds(mol, charge=0)
    assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == Chem.CanonSmiles(smiles)


def test_charged_molecule_needs_its_charge():
    mol = Chem.MolFromXYZBlock(xyz_of("CC(=O)[O-]"))
    rdDetermineBonds.DetermineBonds(mol, charge=-1)
    assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == "CC(=O)[O-]"


def test_orders_only_on_a_molecule_that_already_has_its_bonds():
    # The PDB case: proximity bonding gives the connectivity, every bond single.
    mol = Chem.MolFromXYZBlock(xyz_of("O=C(O)c1ccccc1"))
    rdDetermineBonds.DetermineConnectivity(mol)
    assert all(b.GetBondType() == Chem.BondType.SINGLE for b in mol.GetBonds())
    rdDetermineBonds.DetermineBondOrders(mol, charge=0)
    assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == "O=C(O)c1ccccc1"
