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

"""Tests for turning a ligand residue into an MD-ready molecule.

Every structure here is built from a SMILES, embedded, and written out as PDB
HETATM records with no CONECT lines -- the shape of an uploaded co-crystal. The
contract: the molecule that comes back is the one that was written (same
InChIKey, no hydrogen added), and whatever the file cannot say -- bond orders
without hydrogens, the net charge, which copy -- is refused with a status rather
than guessed.

One case replays a real failure: an agent read a hydrogen-complete ligand with
``Chem.MolFromPDBBlock(sanitize=True)``, got a fully saturated SMILES, and passed
it as the template for an MD run. That template must be refused here, naming the
atoms the structure contradicts.
"""

import pytest
from fastapi.testclient import TestClient
from rdkit import Chem
from rdkit.Chem import AllChem

from app.crystal_ligand import CrystalLigandError, prepare_crystal_ligand
from app.main import app

client = TestClient(app)

# 4-anilinoquinazoline with a nitrile, an amide and one stereocentre: the shape of
# a kinase-style co-crystal ligand, and every bond type the saturated reading loses.
LIGAND = "CNC(=O)C[C@H](Nc1ncnc2cc(OC)c(OC)cc12)c1ccc(C#N)cc1"
PYRAZOLE = "CN(CCCc1[nH]nc(N)c1C#N)c1ncnc2ccccc12"
CARBOXYLATE = "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)[O-]"
PROTEIN = "ATOM      1  CA  ALA A   1      11.104   6.134  -6.504  1.00  0.00           C\n"
WATER = "HETATM 9001  O   HOH A 900      20.000  20.000  20.000  1.00  0.00           O\n"


def embedded(smiles: str, seed: int = 7) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(mol)
    return mol


def hetatm(mol: Chem.Mol, resname="LIG", chain="A", resnum=501, altloc=" ", occupancy=1.0,
           hydrogens="all", serial=1) -> str:
    """HETATM records with unique atom names and no CONECT, as a deposited ligand has."""
    counts: dict[str, int] = {}
    lines = []
    pos = mol.GetConformer().GetPositions()
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        counts[symbol] = counts.get(symbol, 0) + 1
        if symbol == "H":
            parent = atom.GetNeighbors()[0].GetSymbol()
            if hydrogens == "none" or (hydrogens == "polar" and parent == "C"):
                continue
        name = f"{symbol.upper()}{counts[symbol]}"
        name = f" {name:<3}" if len(symbol) == 1 and len(name) < 4 else f"{name:<4}"
        x, y, z = pos[atom.GetIdx()]
        lines.append(f"HETATM{serial:5d} {name}{altloc}{resname:>3} {chain}{resnum:4d}    "
                     f"{x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{0:6.2f}          {symbol:>2}")
        serial += 1
    return "\n".join(lines) + "\n"


def structure(*blocks: str) -> str:
    return PROTEIN + "".join(blocks) + WATER + "END\n"


def key(smiles: str) -> str:
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))


def refusal(**kwargs) -> CrystalLigandError:
    with pytest.raises(CrystalLigandError) as caught:
        prepare_crystal_ligand(**kwargs)
    return caught.value


class TestFromTheStructuresOwnHydrogens:
    def test_the_molecule_written_is_the_molecule_read(self):
        report = prepare_crystal_ligand(structure(hetatm(embedded(LIGAND))), "LIG").report()

        assert report["inchikey"] == key(LIGAND)
        assert report["formal_charge"] == 0
        assert "rdDetermineBonds" in report["source"]

    def test_no_hydrogen_is_added(self):
        mol = embedded(LIGAND)
        prepared = prepare_crystal_ligand(structure(hetatm(mol)), "LIG")

        assert prepared.mol.GetNumAtoms() == mol.GetNumAtoms()
        assert sum(a.GetNumImplicitHs() for a in prepared.mol.GetAtoms()) == 0

    def test_the_stereocentre_comes_from_the_pose(self):
        report = prepare_crystal_ligand(structure(hetatm(embedded(LIGAND))), "LIG").report()
        reference = Chem.MolFromSmiles(LIGAND)
        expected = [label for _, label in Chem.FindMolChiralCenters(reference)]

        assert list(report["stereocentres"].values()) == expected

    def test_an_assumed_neutral_charge_is_said(self):
        report = prepare_crystal_ligand(structure(hetatm(embedded(LIGAND))), "LIG").report()
        assert any("net charge assumed +0" in w for w in report["warnings"])

    def test_the_sdf_keeps_every_hydrogen_and_the_pose(self):
        mol = embedded(LIGAND)
        report = prepare_crystal_ligand(structure(hetatm(mol)), "LIG").report()
        back = Chem.MolFromMolBlock(report["sdf"], removeHs=False)

        assert back.GetNumAtoms() == mol.GetNumAtoms()
        assert back.GetConformer().Is3D()

    def test_atoms_are_reported_by_their_pdb_names(self):
        report = prepare_crystal_ligand(structure(hetatm(embedded(LIGAND))), "LIG").report()
        names = {row["name"] for row in report["atoms"]}
        nitrile_n = [row for row in report["atoms"] if row["element"] == "N" and "triple" in row["bonds"].values()]

        assert {"C1", "N1", "O1"} <= names
        assert len(nitrile_n) == 1


class TestTheNetChargeIsTheCallers:
    def test_a_charged_ligand_without_its_charge_is_refused(self):
        error = refusal(structure_pdb=structure(hetatm(embedded(CARBOXYLATE))), resname="LIG")

        assert error.status == "charge_needed"
        assert "-1" in error.details["rdkit_built_at"]

    def test_a_charged_ligand_with_its_charge_is_built(self):
        report = prepare_crystal_ligand(structure(hetatm(embedded(CARBOXYLATE))), "LIG",
                                        expected_charge=-1).report()

        assert report["inchikey"] == key(CARBOXYLATE)
        assert report["charged_atoms"]

    def test_a_charge_the_hydrogens_contradict_is_refused(self):
        error = refusal(structure_pdb=structure(hetatm(embedded(LIGAND))), resname="LIG", expected_charge=1)
        assert error.status == "charge_mismatch"


class TestWhatTheFileCannotSay:
    def test_heavy_atoms_only_needs_a_template(self):
        error = refusal(structure_pdb=structure(hetatm(embedded(LIGAND), hydrogens="none")), resname="LIG")
        assert error.status == "needs_template"

    def test_polar_hydrogens_only_is_not_read_as_chemistry(self):
        # Docking output: N-H and O-H kept, C-H dropped.
        error = refusal(structure_pdb=structure(hetatm(embedded(LIGAND), hydrogens="polar")), resname="LIG")
        assert error.status == "hydrogens_incomplete"

    def test_a_template_supplies_the_chemistry_of_a_bare_residue(self):
        report = prepare_crystal_ligand(structure(hetatm(embedded(LIGAND), hydrogens="none")), "LIG",
                                        template=LIGAND, template_source="registry").report()

        assert report["inchikey"] == key(LIGAND)
        assert report["source"] == "template (registry)"

    def test_a_molblock_template_works_like_a_smiles(self):
        molblock = Chem.MolToMolBlock(Chem.MolFromSmiles(LIGAND))
        report = prepare_crystal_ligand(structure(hetatm(embedded(LIGAND), hydrogens="none")), "LIG",
                                        template=molblock).report()
        assert report["inchikey"] == key(LIGAND)

    def test_a_bare_residue_warns_that_its_tautomer_is_the_templates(self):
        report = prepare_crystal_ligand(structure(hetatm(embedded(PYRAZOLE), hydrogens="none")), "LIG",
                                        template=PYRAZOLE).report()
        assert any("tautomers" in w for w in report["warnings"])


class TestTemplatesAreCheckedAgainstTheStructure:
    def test_a_template_that_agrees_with_the_hydrogens_passes(self):
        report = prepare_crystal_ligand(structure(hetatm(embedded(LIGAND))), "LIG", template=LIGAND).report()
        check = next(c for c in report["checks"] if c["check"].startswith("template hydrogens"))

        assert check["passed"] is True

    def test_the_saturated_reading_of_the_pdb_is_refused(self):
        # What the agent did: sanitize the residue as read, then use its SMILES.
        block = hetatm(embedded(LIGAND))
        saturated = Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolToSmiles(
            Chem.MolFromPDBBlock(block, removeHs=False, sanitize=True))))
        assert Chem.MolFromSmiles(saturated).GetNumAtoms() == Chem.MolFromSmiles(LIGAND).GetNumAtoms()

        error = refusal(structure_pdb=structure(block), resname="LIG", template=saturated)

        assert error.status == "template_mismatch"
        mismatch = error.details["mismatches"][0]
        assert mismatch["template_H"] != mismatch["structure_H"]

    def test_a_template_of_another_molecule_is_refused(self):
        error = refusal(structure_pdb=structure(hetatm(embedded(LIGAND))), resname="LIG", template="c1ccccc1CCN")
        assert error.status == "template_mismatch"

    def test_an_unreadable_template_is_refused(self):
        error = refusal(structure_pdb=structure(hetatm(embedded(LIGAND))), resname="LIG", template="not a molecule(")
        assert error.status == "bad_template"


class TestWhichResidue:
    def test_several_copies_need_chain_and_resnum(self):
        mol = embedded(LIGAND)
        pdb = structure(hetatm(mol, chain="A"), hetatm(mol, chain="B", serial=200))

        assert refusal(structure_pdb=pdb, resname="LIG").status == "ambiguous_residue"
        assert prepare_crystal_ligand(pdb, "LIG", chain="B").residue["chain"] == "B"

    def test_a_missing_residue_lists_what_is_there(self):
        error = refusal(structure_pdb=structure(hetatm(embedded(LIGAND))), resname="XYZ")

        assert error.status == "not_found"
        assert "LIG" in error.details["heterogens"]
        assert "HOH" not in error.details["heterogens"]

    def test_a_file_without_atom_records_is_unreadable(self):
        assert refusal(structure_pdb="HEADER nothing\n", resname="LIG").status == "unreadable"

    def test_other_heterogens_are_reported_and_water_is_not(self):
        pdb = structure(hetatm(embedded(LIGAND)), hetatm(embedded("OCC(O)C(=O)O"), resname="GOL", resnum=600,
                                                        serial=300))
        report = prepare_crystal_ligand(pdb, "LIG").report()
        assert report["other_heterogens"] == {"GOL": 1}


class TestAlternateConformations:
    def pdb(self):
        return structure(hetatm(embedded(LIGAND, seed=7), altloc="A", occupancy=0.3),
                         hetatm(embedded(LIGAND, seed=11), altloc="B", occupancy=0.7, serial=200))

    def test_the_highest_occupancy_is_used_by_default(self):
        prepared = prepare_crystal_ligand(self.pdb(), "LIG")
        assert prepared.residue["altloc"] == "B"

    def test_the_other_conformation_is_reported_with_its_distance(self):
        report = prepare_crystal_ligand(self.pdb(), "LIG").report()
        other = next(r for r in report["altlocs"] if not r["used"])

        assert other["id"] == "A" and other["occupancy"] == 0.3
        assert other["same_molecule"] is True
        assert other["max_shift_A"] > 0
        assert any("alternate conformations" in w for w in report["warnings"])

    def test_an_altloc_can_be_chosen(self):
        assert prepare_crystal_ligand(self.pdb(), "LIG", altloc="A").residue["altloc"] == "A"


class TestEndpoint:
    def test_a_ligand_comes_back_with_its_sdf_and_report(self):
        response = client.post("/crystal-ligand", json={
            "structure_pdb": structure(hetatm(embedded(LIGAND))), "resname": "LIG"})
        body = response.json()

        assert response.status_code == 200
        assert body["success"] is True and body["status"] == "ok"
        assert body["inchikey"] == key(LIGAND)
        assert "M  END" in body["sdf"]

    def test_a_refusal_carries_its_status_and_details(self):
        response = client.post("/crystal-ligand", json={
            "structure_pdb": structure(hetatm(embedded(LIGAND), hydrogens="none")), "resname": "LIG"})
        body = response.json()

        assert response.status_code == 200
        assert body["success"] is False
        assert body["status"] == "needs_template"
        assert body["error"] and body["details"]["heavy_atoms"] == Chem.MolFromSmiles(LIGAND).GetNumAtoms()
