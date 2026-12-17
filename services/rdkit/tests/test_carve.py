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

"""Tests for carving a posed ligand into fragments that keep their coordinates.

The fixture is built the way the real input arrives: embed a molecule once, write
it as a HETATM block on a ligand chain, and carve that. The coordinates are then
known exactly, so "the piece kept its pose" is checkable rather than plausible.

Two assertions here are the whole point of the module and were both wrong on the
first attempt. A piece must come back as the group it actually is -- break the
glycosidic bond off adenine and the naive path returns a non-aromatic
``NC1NCNC2NCNC12``, which parses, looks like a molecule, and is not adenine. And
a urea has to survive the cut, because BRICS cuts the amide bond itself and
leaves the group that made the hydrogen bonds as three one-atom remnants.
"""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from app.carve import CONTACT_TOLERANCE_A, carve_posed_ligand

# An adenosine-like ligand: aromatic base on a glycosidic bond, a sugar with a
# diol, a thioether linker, a urea, a saturated hydrophobe. Every junction this
# module has to get right is in it, and it is the shape of the reference ligand
# in `smdd_003_5MW4_0`.
NUCLEOSIDE = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](CSCCCNC(=O)NC2CCCCC2)[C@@H](O)[C@H]1O"

# No BRICS bond and no acyclic single bond between two substituted heavy atoms.
NAPHTHALENE = "c1ccc2ccccc2c1"


def as_complex(smiles: str, chain: str = "L", seed: int = 0xC0FFEE) -> tuple[str, Chem.Mol]:
    """Embed a molecule and write it as a HETATM block on ``chain``.

    Written through RDKit's own PDB writer rather than by hand: the chain id
    lives in column 22 and an off-by-one there produces a file that parses and
    contains nothing on the chain the caller asked for.
    """
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0
    AllChem.MMFFOptimizeMolecule(mol)

    for index, atom in enumerate(mol.GetAtoms()):
        info = Chem.AtomPDBResidueInfo()
        info.SetResidueName("LIG")
        info.SetResidueNumber(1)
        info.SetChainId(chain)
        info.SetName(f"{atom.GetSymbol():<2}{index:<2}"[:4])
        info.SetIsHeteroAtom(True)
        atom.SetMonomerInfo(info)

    return Chem.MolToPDBBlock(mol), mol


@pytest.fixture(scope="module")
def nucleoside_complex() -> tuple[str, Chem.Mol]:
    return as_complex(NUCLEOSIDE)


@pytest.fixture(scope="module")
def carved(nucleoside_complex) -> dict:
    pdb, _ = nucleoside_complex
    report, error = carve_posed_ligand(pdb, "L", template_smiles=NUCLEOSIDE)
    assert error is None, error
    return report


def piece_smiles(report: dict) -> set[str]:
    return {piece["smiles"] for piece in report["pieces"]}


class TestTheCut:
    def test_cuts_on_brics_when_it_can(self, carved):
        assert carved["cut_scheme"] == "brics"
        assert carved["bonds_cut"] > 0

    def test_recovers_the_ligand_it_was_given(self, carved):
        canonical = Chem.MolToSmiles(Chem.MolFromSmiles(NUCLEOSIDE))
        assert Chem.MolToSmiles(Chem.MolFromSmiles(carved["ligand_smiles"])) == canonical

    def test_every_heavy_atom_lands_in_exactly_one_piece(self, carved):
        owned = [i for piece in carved["pieces"] for i in piece["atom_indices"]]
        owned += [i for piece in carved["remnants"] for i in piece["atom_indices"]]
        assert len(owned) == len(set(owned))
        assert len(owned) == carved["ligand_heavy_atoms"]

    def test_a_single_fused_ring_has_nothing_to_cut(self):
        pdb, _ = as_complex(NAPHTHALENE)
        report, error = carve_posed_ligand(pdb, "L", template_smiles=NAPHTHALENE)
        assert report is None
        assert "replace the ring" in error

    def test_names_the_chain_when_it_is_wrong(self, nucleoside_complex):
        pdb, _ = nucleoside_complex
        report, error = carve_posed_ligand(pdb, "Z")
        assert report is None
        assert "chain 'Z'" in error


class TestThePiecesAreRealGroups:
    def test_the_aromatic_base_survives_the_glycosidic_cut(self, carved):
        """The failure this module exists to avoid.

        Break the bond at N9 and that nitrogen is still flagged aromatic with no
        substituent and no hydrogen. Sanitization fails to kekulize, the naive
        fallback drops aromaticity, and the piece comes back as
        ``NC1NCNC2NCNC12`` -- which parses and is not adenine.
        """
        adenine = Chem.MolToSmiles(Chem.MolFromSmiles("Nc1ncnc2[nH]cnc12"))
        assert adenine in {Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in piece_smiles(carved)}

    def test_every_piece_is_aromatic_where_the_parent_was(self, carved):
        parent = Chem.MolFromSmiles(carved["ligand_smiles"])
        expected = sum(1 for atom in parent.GetAtoms() if atom.GetIsAromatic())
        got = sum(
            1
            for piece in carved["pieces"]
            for atom in Chem.MolFromSmiles(piece["smiles"]).GetAtoms()
            if atom.GetIsAromatic()
        )
        assert got == expected

    def test_the_urea_is_not_shredded(self, carved):
        """BRICS cuts the amide bond itself, so absorption has to put it back.

        Without it the group that makes the hydrogen bonds arrives as ``N``,
        ``C=O`` and ``N``: three one-atom pieces and no urea.
        """
        carbonyl_and_nitrogen = Chem.MolFromSmarts("[CX3](=O)[NX3]")
        assert any(
            Chem.MolFromSmiles(s).HasSubstructMatch(carbonyl_and_nitrogen)
            for s in piece_smiles(carved)
        )

    def test_nothing_too_small_to_pin_is_left_over(self, carved):
        # Absorption should leave no remnants at all on a molecule whose every
        # fragment has a substantial neighbour.
        assert carved["remnants"] == []
        assert all(piece["heavy_atoms"] >= 3 for piece in carved["pieces"])

    def test_every_piece_parses(self, carved):
        for piece in carved["pieces"]:
            assert Chem.MolFromSmiles(piece["smiles"]) is not None, piece["smiles"]


class TestThePosesAreKept:
    def test_every_carved_atom_sits_where_it_did(self, carved, nucleoside_complex):
        """The property a SMILES edit cannot have.

        A fragment written as text has no position. These must coincide with the
        parent's own coordinates to within nothing at all.
        """
        _, parent = nucleoside_complex
        conformer = parent.GetConformer()
        parent_positions = np.array(
            [list(conformer.GetAtomPosition(i)) for i in range(parent.GetNumAtoms())]
        )

        for piece in carved["pieces"]:
            mol = Chem.MolFromMolBlock(piece["sdf"], removeHs=True)
            assert mol is not None and mol.GetNumConformers() == 1
            own = mol.GetConformer()
            for index in range(mol.GetNumAtoms()):
                point = np.array(list(own.GetAtomPosition(index)))
                nearest = np.min(np.linalg.norm(parent_positions - point, axis=1))
                assert nearest < 1e-3, (piece["smiles"], index, nearest)

    def test_the_sdf_is_readable_as_a_posed_fragment(self, carved):
        # This is exactly what fragment_link takes as fragment_sdf_refs.
        for piece in carved["pieces"]:
            mol = Chem.MolFromMolBlock(piece["sdf"])
            assert mol is not None
            assert mol.GetNumConformers() == 1

    def test_the_centroid_is_the_pieces_own(self, carved):
        # Checked against the piece's own SDF rather than by indexing back into
        # the parent, because the reader drops hydrogens and the indices are
        # the carved molecule's, not the caller's.
        for piece in carved["pieces"]:
            mol = Chem.MolFromMolBlock(piece["sdf"], removeHs=True)
            conformer = mol.GetConformer()
            expected = np.mean(
                [list(conformer.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())],
                axis=0,
            )
            assert np.allclose(piece["centroid"], expected, atol=1e-2)


class TestContactAttribution:
    def _contact_at(self, parent: Chem.Mol, atom_index: int, key: str) -> dict:
        position = parent.GetConformer().GetAtomPosition(atom_index)
        return {"key": key, "ligand_point": [position.x, position.y, position.z]}

    def test_a_contact_goes_to_the_piece_holding_its_atom(
        self, nucleoside_complex
    ):
        pdb, parent = nucleoside_complex
        # Atom 0 is the exocyclic amine of the base.
        contacts = [self._contact_at(parent, 0, "A:188:hbond")]
        report, error = carve_posed_ligand(
            pdb, "L", template_smiles=NUCLEOSIDE, contacts=contacts
        )
        assert error is None
        owner = [p for p in report["pieces"] if "A:188:hbond" in p["contacts"]]
        assert len(owner) == 1
        assert 0 in owner[0]["atom_indices"]
        assert report["unattributed_contacts"] == []

    def test_a_contact_nowhere_near_the_ligand_is_reported_unattributed(
        self, nucleoside_complex
    ):
        # Silently dropping it would read as a piece that makes no contacts.
        pdb, _ = nucleoside_complex
        contacts = [{"key": "A:999:hbond", "ligand_point": [500.0, 500.0, 500.0]}]
        report, error = carve_posed_ligand(
            pdb, "L", template_smiles=NUCLEOSIDE, contacts=contacts
        )
        assert error is None
        assert report["unattributed_contacts"] == ["A:999:hbond"]
        assert all(not p["contacts"] for p in report["pieces"])

    def test_the_tolerance_covers_a_ring_centroid(self, nucleoside_complex):
        # PLIP reports a ring centroid for pi-stacking, not an atom, so the
        # tolerance has to reach from a centroid to the nearest ring atom.
        assert CONTACT_TOLERANCE_A >= 1.4

    def test_contact_bearing_pieces_are_listed_and_ranked_first(
        self, nucleoside_complex
    ):
        pdb, parent = nucleoside_complex
        contacts = [self._contact_at(parent, 0, "A:188:hbond")]
        report, error = carve_posed_ligand(
            pdb, "L", template_smiles=NUCLEOSIDE, contacts=contacts
        )
        assert error is None
        assert report["contact_bearing"]
        # Ordering is the recommendation: the pieces that earn their place first.
        assert report["pieces"][0]["contacts"] == ["A:188:hbond"]


class TestWhatItWarnsAbout:
    def test_a_carve_that_removed_nothing_says_so(self):
        """One piece holding every atom reads as a successful carve otherwise.

        Ethylnaphthalene is the small case: the one cuttable bond yields the
        ring system plus a two-atom ethyl, which absorption puts straight back.
        The same shape arises on the three macrocyclic type-3 references, where
        cutting a ring bond opens the ring without separating anything.
        """
        decorated_ring = "CCc1ccc2ccccc2c1"
        pdb, _ = as_complex(decorated_ring)
        report, error = carve_posed_ligand(pdb, "L", template_smiles=decorated_ring)
        assert error is None
        assert len(report["pieces"]) == 1
        assert report["oversized_pieces"] == [report["pieces"][0]["index"]]
        assert any("nothing was actually removed" in w for w in report["warnings"])
        assert any("ring system itself has to be replaced" in w for w in report["warnings"])

    def test_a_normal_ligand_warns_about_nothing(self, carved):
        assert carved["warnings"] == []


class TestWithoutATemplate:
    def test_a_pdb_block_alone_still_carves(self, nucleoside_complex):
        """A PDB block carries no bond orders, so this is the degraded path.

        It must still produce posed pieces rather than fail, because a caller may
        not have the reference SMILES -- but the pieces will not be aromatic and
        that is worth knowing rather than hiding.
        """
        pdb, _ = nucleoside_complex
        report, error = carve_posed_ligand(pdb, "L")
        assert error is None
        assert report["pieces"]
