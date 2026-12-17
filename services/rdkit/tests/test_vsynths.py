# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for open Apache-2.0 RDKit V-SYNTHES hierarchical synthon screening in services/rdkit."""

from __future__ import annotations

import sys

from rdkit import Chem
from rdkit.Chem import AllChem

from app.vsynths import enumerate_products, list_open_reactions, prepare_mels, triage_mel_poses


def _make_3d_sdf(smiles: str, offset=(0.0, 0.0, 0.0)) -> str:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    mol = Chem.RemoveHs(mol)
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (p.x + offset[0], p.y + offset[1], p.z + offset[2]))
    return Chem.MolToMolBlock(mol)


def test_open_vsynths_3_stage_pipeline_and_forbidden_smarts():
    rxns = list_open_reactions()
    assert len(rxns) >= 6

    # Stage 1: Prepare MELs from built-in open seed set (Enamine entries rejected if passed)
    s1 = prepare_mels(reaction_ids=["amide_coupling", "suzuki_coupling"], max_mels=50)
    assert s1["success"] is True
    assert s1["num_mels"] >= 6
    assert s1["virtual_space_size"] > 0

    # Stage 2: Triage docked MEL poses in a synthetic receptor pocket
    # Place protein shell surrounding the pocket at radius ~7 A (high burial, open interior)
    pdb_lines = []
    idx = 1
    for x in (-7.0, 7.0):
        for y in (-5.0, 0.0, 5.0):
            for z in (-5.0, 0.0, 5.0):
                pdb_lines.append(
                    f"ATOM  {idx:5d}  CA  ALA A{idx:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C"
                )
                idx += 1
    receptor_pdb = "\n".join(pdb_lines) + "\nEND\n"

    sample_mels = [m for m in s1["mels"] if m["reaction_id"] == "amide_coupling"][:4]
    poses = [
        {
            **m,
            "score": -7.2 - 0.1 * i,
            "sdf": _make_3d_sdf(m["mel_smiles"]),
        }
        for i, m in enumerate(sample_mels)
    ]
    s2 = triage_mel_poses(receptor_pdb=receptor_pdb, poses=poses, min_free_depth_a=2.5, min_burial=0.05, top_k=3)
    assert s2["success"] is True
    assert s2["num_passed"] >= 1
    assert s2["selected_mels"][0]["free_depth_a"] >= 2.5

    # Stage 3: Enumerate 2-component products and verify forbidden_smarts excludes fluorinated rings
    s3_all = enumerate_products(selected_mels=s2["selected_mels"], max_products=50)
    assert s3_all["success"] is True
    assert s3_all["num_passed_gates"] >= 2

    s3_no_f = enumerate_products(
        selected_mels=s2["selected_mels"],
        max_products=50,
        forbidden_smarts=[{"name": "no_fluorine", "smarts": "[F]"}],
    )
    assert s3_no_f["success"] is True
    assert all("F" not in p["smiles"] for p in s3_no_f["products"])
    assert "torch" not in sys.modules
