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

"""Tests for forbidden_smarts/required_smarts gates and PoseBusters /pose-validate."""

from __future__ import annotations

import gemmi
import numpy as np
from fastapi.testclient import TestClient
from rdkit import Chem
from rdkit.Chem import AllChem

from app.gates import evaluate
from app.main import app
from app.pose_validate import validate_poses


def _make_ligand_sdf(smiles: str, translate: tuple[float, float, float]) -> str:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    AllChem.MMFFOptimizeMolecule(mol)
    conf = mol.GetConformer()
    # Center the oxygen atom (or atom 0) at `translate`.
    target_idx = next(
        (a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 8), 0
    )
    anchor = conf.GetAtomPosition(target_idx)
    dx = translate[0] - anchor.x
    dy = translate[1] - anchor.y
    dz = translate[2] - anchor.z
    for idx in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(idx, (p.x + dx, p.y + dy, p.z + dz))
    return Chem.MolToMolBlock(mol)


# Minimal receptor containing THR376 with OG1 at (0.000, 0.000, 0.000).
THR376_RECEPTOR_PDB = """\
ATOM      1  N   THR A 376      -2.400  -2.400   0.000  1.00 20.00           N
ATOM      2  CA  THR A 376      -1.500  -1.200   0.000  1.00 20.00           C
ATOM      3  C   THR A 376      -2.400  -0.000   0.000  1.00 20.00           C
ATOM      4  O   THR A 376      -3.620  -0.100   0.000  1.00 20.00           O
ATOM      5  CB  THR A 376      -0.600  -1.200   1.200  1.00 20.00           C
ATOM      6  OG1 THR A 376       0.000   0.000   0.000  1.00 20.00           O
ATOM      7  CG2 THR A 376      -1.350  -1.200   2.500  1.00 20.00           C
END
"""


class TestCustomSmartsGates:
    def test_forbidden_smarts_rejects_quinazoline_and_passes_pyridine(self):
        report, err = evaluate(
            ["c1ccc2ncncc2c1", "c1ccncc1C(=O)N"],
            forbidden_smarts=[{"name": "quinazoline", "smarts": "c1ccc2ncncc2c1"}],
        )
        assert err is None
        assert report is not None
        by_smi = {r["smiles"]: r for r in report.results}

        q = by_smi["c1ccc2ncncc2c1"]
        assert q["passed"] is False
        fgate = next(g for g in q["gates"] if g["name"] == "forbidden_smarts")
        assert fgate["passed"] is False
        assert fgate["hits"] == ["quinazoline"]

        p = by_smi["c1ccncc1C(=O)N"]
        assert p["passed"] is True

    def test_required_smarts_enforces_mandatory_motif(self):
        report, err = evaluate(
            ["c1ccccc1S(=O)(=O)N", "c1ccccc1C(=O)N"],
            required_smarts=[{"name": "sulfonamide", "smarts": "S(=O)(=O)N"}],
        )
        assert err is None
        by_smi = {r["smiles"]: r for r in report.results}
        assert by_smi["c1ccccc1S(=O)(=O)N"]["passed"] is True
        miss = by_smi["c1ccccc1C(=O)N"]
        assert miss["passed"] is False
        rgate = next(g for g in miss["gates"] if g["name"] == "required_smarts")
        assert rgate["missing"] == ["sulfonamide"]

    def test_invalid_smarts_returns_clear_error(self):
        report, err = evaluate(["CCO"], forbidden_smarts=["[not-valid-smarts"])
        assert report is None
        assert err is not None
        assert "Invalid forbidden_smarts" in err


class TestPoseBustersValidation:
    def test_batch_dock_catches_2_1_a_oxygen_clash_and_passes_clean_pose(self):
        # Position ethanol so its nearest atom sits ~3.6 A from THR376 OG1:
        # clear of vdW clash (>2.8 A) and within PoseBusters' 5.0 A contact cutoff.
        clean_sdf = _make_ligand_sdf("CCO", (5.8, 0.0, 0.0))
        clash_sdf = _make_ligand_sdf("CCO", (2.1, 0.0, 0.0))

        report, err = validate_poses(
            receptor_pdb=THR376_RECEPTOR_PDB,
            ligands=[
                {"name": "clean_pose", "sdf": clean_sdf, "template_smiles": "CCO"},
                {"name": "clash_pose", "sdf": clash_sdf, "template_smiles": "CCO"},
            ],
        )
        assert err is None
        assert report is not None
        assert report["total"] == 2
        by_name = {r["name"]: r for r in report["results"]}

        assert by_name["clean_pose"]["passes_all"] is True
        assert 2.8 <= by_name["clean_pose"]["min_protein_ligand_distance_a"] <= 5.0

        bad = by_name["clash_pose"]
        assert bad["passes_all"] is False
        assert "minimum_distance_to_protein" in bad["failed_checks"]
        assert bad["min_protein_ligand_distance_a"] <= 2.15
        assert bad["worst_clash"] is not None
        assert bad["worst_clash"]["receptor_residue"] == "A:THR376"
        assert bad["worst_clash"]["receptor_atom"] == "OG1"

    def test_complex_mmcif_extraction_via_gemmi(self):
        # Build a tiny complex in gemmi (THR376 + clashing benzene-ol ligand on chain L1),
        # serialize as mmCIF, and validate via /pose-validate endpoint.
        st = gemmi.read_pdb_string(THR376_RECEPTOR_PDB)
        lig_mol = Chem.MolFromMolBlock(_make_ligand_sdf("c1ccccc1O", (2.05, 0.0, 0.0)))
        lig_pdb = Chem.MolToPDBBlock(lig_mol)
        lig_st = gemmi.read_pdb_string(lig_pdb)
        lig_chain = gemmi.Chain("L1")
        for res in lig_st[0][0]:
            res.name = "LIG"
            lig_chain.add_residue(res)
        st[0].add_chain(lig_chain)
        mmcif_text = st.make_mmcif_document().as_string()

        client = TestClient(app)
        resp = client.post(
            "/pose-validate",
            json={
                "complex_mmcif": mmcif_text,
                "ligand_chains": [{"chain_id": "L1", "template_smiles": "c1ccccc1O"}],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is True
        assert body["total"] == 1
        assert body["failed"] == 1
        assert body["results"][0]["passes_all"] is False
        assert "minimum_distance_to_protein" in body["results"][0]["failed_checks"]

    def test_fast_mode_skips_energy_ratio_and_catches_clash(self):
        from app.pose_validate import _build_buster_config

        full_cfg = _build_buster_config(include_energy_ratio=True)
        energy_mods = [m for m in full_cfg["modules"] if m.get("function") == "energy_ratio"]
        assert len(energy_mods) == 1
        assert energy_mods[0]["parameters"]["num_threads"] >= 1

        fast_cfg = _build_buster_config(include_energy_ratio=False)
        assert not any(m.get("function") == "energy_ratio" for m in fast_cfg["modules"])

        clean_sdf = _make_ligand_sdf("CCO", (5.8, 0.0, 0.0))
        clash_sdf = _make_ligand_sdf("CCO", (2.1, 0.0, 0.0))
        client = TestClient(app)
        resp = client.post(
            "/pose-validate",
            json={
                "receptor_pdb": THR376_RECEPTOR_PDB,
                "ligands": [
                    {"name": "clean_pose", "sdf": clean_sdf, "template_smiles": "CCO"},
                    {"name": "clash_pose", "sdf": clash_sdf, "template_smiles": "CCO"},
                ],
                "include_energy_ratio": False,
                "timeout_s": 30.0,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is True
        assert body["truncated"] is False
        assert body["total"] == 2
        by_name = {r["name"]: r for r in body["results"]}
        assert by_name["clean_pose"]["passes_all"] is True
        assert "internal_energy" not in by_name["clean_pose"]["checks"]
        assert by_name["clash_pose"]["passes_all"] is False
        assert "minimum_distance_to_protein" in by_name["clash_pose"]["failed_checks"]

    def test_pocket_cropping_preserves_clash_and_drops_distant_residues(self):
        from app.pose_validate import _crop_receptor_pdb_for_ligands

        # Build a large receptor (>500 atoms) combining THR376 near origin with
        # distant decoy residues 80 A away.
        decoy_lines = []
        serial = 10
        for res_i in range(1, 90):
            x = 80.0 + (res_i % 10) * 1.5
            y = 80.0 + (res_i // 10) * 1.5
            for a_i, aname in enumerate(("N", "CA", "C", "O", "CB", "CG")):
                decoy_lines.append(
                    f"ATOM  {serial:5d}  {aname:<3s} ALA A{res_i:4d}    "
                    f"{x + a_i * 0.4:8.3f}{y:8.3f}{80.0:8.3f}  1.00 20.00           C"
                )
                serial += 1
        big_receptor = THR376_RECEPTOR_PDB.replace("END\n", "") + "\n".join(decoy_lines) + "\nEND\n"

        clean_sdf = _make_ligand_sdf("CCO", (5.8, 0.0, 0.0))
        clash_sdf = _make_ligand_sdf("CCO", (2.1, 0.0, 0.0))
        mols = [Chem.MolFromMolBlock(clean_sdf, removeHs=False), Chem.MolFromMolBlock(clash_sdf, removeHs=False)]

        cropped = _crop_receptor_pdb_for_ligands(big_receptor, mols)
        assert "THR A 376" in cropped
        assert len(cropped.splitlines()) < 30

        report, err = validate_poses(
            receptor_pdb=big_receptor,
            ligands=[
                {"name": "clean_pose", "sdf": clean_sdf, "template_smiles": "CCO"},
                {"name": "clash_pose", "sdf": clash_sdf, "template_smiles": "CCO"},
            ],
            include_energy_ratio=False,
        )
        assert err is None
        assert report is not None
        by_name = {r["name"]: r for r in report["results"]}
        assert by_name["clean_pose"]["passes_all"] is True
        assert by_name["clash_pose"]["passes_all"] is False

    def test_timeout_s_truncates_cleanly_without_hanging(self, monkeypatch):
        from app import pose_validate as pv

        clean_sdf = _make_ligand_sdf("CCO", (5.8, 0.0, 0.0))
        ticks = iter([100.0, 100.1, 106.0])
        monkeypatch.setattr(pv.time, "monotonic", lambda: next(ticks, 106.0))

        report, err = validate_poses(
            receptor_pdb=THR376_RECEPTOR_PDB,
            ligands=[
                {"name": "lig1", "sdf": clean_sdf, "template_smiles": "CCO"},
                {"name": "lig2", "sdf": clean_sdf, "template_smiles": "CCO"},
                {"name": "lig3", "sdf": clean_sdf, "template_smiles": "CCO"},
            ],
            include_energy_ratio=False,
            timeout_s=5.0,
        )
        assert err is None
        assert report is not None
        assert report["truncated"] is True
        assert report["total"] == 1
        assert report["results"][0]["name"] == "lig1"
