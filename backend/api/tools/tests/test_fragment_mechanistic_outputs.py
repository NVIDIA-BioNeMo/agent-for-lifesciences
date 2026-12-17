# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend tests for PR #2 mechanistic outputs & json_ref exports on fragment/carve tools."""

from __future__ import annotations

import json

import pytest
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.service import DataStorageService
from api.tools.base import ContentType
from api.tools.carve_ligand import CarveLigandTool
from api.tools.fragment_exit_vectors import FragmentExitVectorsTool
from api.tools.fragment_link import FragmentLinkTool

DUMMY_SDF = "frag\n  test\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\nM  END\n$$$$\n"
DUMMY_PDB = "ATOM      1  CA  ALA A  10       0.000   0.000   0.000  1.00 20.00           C\nEND\n"


@pytest.fixture
def storage():
    return DataStorageService(repository=InMemoryDataArtifactRepository())


@pytest.mark.asyncio
async def test_fragment_exit_vectors_prints_corridor_and_stores_geometry_json(storage):
    f0 = await storage.store("sdf", DUMMY_SDF.encode(), metadata={})
    f1 = await storage.store("sdf", DUMMY_SDF.encode(), metadata={})
    pdb = await storage.store("pdb", DUMMY_PDB.encode(), metadata={})

    tool = FragmentExitVectorsTool()
    tool._storage = storage

    async def fake_call(*_a, **_kw):
        return {
            "success": True,
            "fragments": [
                {"index": 0, "smiles": "c1ccccc1", "num_heavy_atoms": 6, "molecular_weight": 78.1, "num_sites": 6, "sites": []},
                {"index": 1, "smiles": "c1ccncc1", "num_heavy_atoms": 6, "molecular_weight": 79.1, "num_sites": 5, "sites": []},
            ],
            "rotatable_bonds_used": 0,
            "rb_headroom": 8,
            "rb_max": 10,
            "pocket_atoms": 120,
            "fragment_separation": [{"fragment_a": 0, "fragment_b": 1, "closest_heavy_distance": 6.5}],
            "pairs": [
                {
                    "pair_id": "F0:C0|F1:C2",
                    "fragment_a": 0,
                    "fragment_b": 1,
                    "atom_a": 0,
                    "atom_b": 2,
                    "env_a": "aromatic CH",
                    "env_b": "aromatic CH",
                    "anchor_distance": 7.1,
                    "exit_vector_angle": 165.0,
                    "tube_clearance": 3.4,
                    "linker_atoms_min": 4,
                    "linker_atoms_max": 7,
                    "saturated_chain_rb_cost": 5,
                    "requires_rigid_linker": False,
                    "corridor_residues": {
                        "polar_opportunities": [
                            {"residue": "GLY42", "chain": "A", "atom": "O", "backbone_or_sidechain": "backbone", "clearance_A": 3.2}
                        ],
                        "steric_walls": [
                            {"residue": "LEU55", "chain": "A", "atom": "CB", "clearance_A": 2.3}
                        ],
                    },
                    "templates": {"safe": "c1ccccc1.[*{4-7}].c1ccncc1", "marker": "*c1ccccc1.*c1ccncc1", "mask_min": 4, "mask_max": 7},
                    "linkers": [],
                    "warnings": [],
                }
            ],
            "candidates": [],
            "warnings": [],
        }

    tool._call_service = fake_call
    res = await tool.execute({"fragment_sdf_refs": [f0, f1], "pocket_pdb_ref": pdb})
    msg = res.to_tool_response()
    assert "Fragment 0: c1ccccc1" in msg
    assert "aromatic CH" in msg
    assert "GLY42(A):O [backbone, 3.2 A]" in msg
    assert "LEU55(A):CB (2.3 A)" in msg
    jref = res.metadata["geometry_json_ref"]
    assert jref in msg
    data = json.loads((await storage.retrieve(jref)).decode())
    assert data["pairs"][0]["corridor_residues"]["polar_opportunities"][0]["residue"] == "GLY42"


@pytest.mark.asyncio
async def test_fragment_link_prints_closest_contact_residue_and_stores_results_json(storage):
    f0 = await storage.store("sdf", DUMMY_SDF.encode(), metadata={})
    f1 = await storage.store("sdf", DUMMY_SDF.encode(), metadata={})
    pdb = await storage.store("pdb", DUMMY_PDB.encode(), metadata={})

    tool = FragmentLinkTool()
    tool._storage = storage

    async def fake_call(endpoint, **_kw):
        if endpoint == "/constrained-pose":
            return {
                "success": True,
                "results": [
                    {
                        "smiles": "c1ccc(CCCc2ccccc2)cc1",
                        "verified": True,
                        "max_fragment_rmsd": 0.18,
                        "strain": 4.2,
                        "min_protein_distance": 2.35,
                        "closest_protein_contact": {
                            "candidate_atom_idx": 7,
                            "candidate_element": "C",
                            "is_linker_atom": True,
                            "residue": "PHE117",
                            "chain": "A",
                            "protein_atom": "CE1",
                            "distance": 2.35,
                        },
                        "num_linker_atoms": 3,
                        "pose_sdf": DUMMY_SDF,
                    }
                ],
            }
        return {"success": True, "results": []}

    tool._call_service = fake_call
    res = await tool.execute(
        {
            "fragment_sdf_refs": [f0, f1],
            "pocket_pdb_ref": pdb,
            "candidate_smiles": ["c1ccc(CCCc2ccccc2)cc1"],
        }
    )
    msg = res.to_tool_response()
    assert "linker C7 <-> PHE117(A):CE1" in msg
    jref = res.metadata["results_json_ref"]
    assert jref in msg
    stored = json.loads((await storage.retrieve(jref)).decode())
    assert stored["results"][0]["closest_protein_contact"]["residue"] == "PHE117"


@pytest.mark.asyncio
async def test_carve_ligand_prints_centroids_gaps_and_stores_pieces_json(storage):
    pdb = await storage.store("pdb", DUMMY_PDB.encode(), metadata={})
    tool = CarveLigandTool()
    tool._storage = storage

    async def fake_call(*_a, **_kw):
        return {
            "success": True,
            "ligand_identifier": "LIG:L:1",
            "ligand_smiles": "c1ccc(OC(=O)c2ccccc2)cc1",
            "ligand_heavy_atoms": 15,
            "cut_scheme": "brics",
            "bonds_cut": 1,
            "pieces": [
                {
                    "index": 0,
                    "smiles": "c1ccccc1O",
                    "heavy_atoms": 7,
                    "contacts": ["A:10:hbond"],
                    "centroid": [1.0, 2.0, 3.0],
                    "sdf": DUMMY_SDF,
                },
                {
                    "index": 1,
                    "smiles": "O=Cc1ccccc1",
                    "heavy_atoms": 8,
                    "contacts": ["A:20:hydrophobic"],
                    "centroid": [7.0, 2.0, 3.0],
                    "sdf": DUMMY_SDF,
                },
            ],
            "contact_bearing": [0, 1],
            "contact_piece_gaps": [{"piece_a": 0, "piece_b": 1, "centroid_distance_A": 6.0}],
            "unattributed_contacts": [],
            "warnings": [],
        }

    tool._call_service = fake_call
    res = await tool.execute({"structure_ref": pdb, "ligand_chain": "L"})
    assert res.content_type is ContentType.TEXT
    assert "Carved LIG:L:1 (15 heavy atoms)" in res.data
    assert "centroid=(1.0,2.0,3.0)" in res.data
    assert "6.0 A" in res.data
    jref = res.metadata["pieces_json_ref"]
    assert jref in res.data
    stored = json.loads((await storage.retrieve(jref)).decode())
    assert stored["contact_piece_gaps"][0]["centroid_distance_A"] == 6.0


@pytest.mark.asyncio
async def test_fragment_exit_vectors_stores_single_fragment_growth_templates_and_cone_anchors(storage):
    f0 = await storage.store("sdf", DUMMY_SDF.encode(), metadata={})
    pdb = await storage.store("pdb", DUMMY_PDB.encode(), metadata={})

    tool = FragmentExitVectorsTool()
    tool._storage = storage

    async def fake_call(*_a, **_kw):
        return {
            "success": True,
            "fragments": [{"index": 0, "smiles": "c1ccccc1", "num_heavy_atoms": 6, "molecular_weight": 78.05, "num_sites": 6}],
            "rotatable_bonds_used": 0,
            "rb_headroom": 8,
            "rb_max": 10,
            "pocket_atoms": 1500,
            "pairs": [],
            "growth": {
                "rb_headroom": 8,
                "lead_headroom": {
                    "fragment_heavy_atoms": 6,
                    "fragment_mw": 78.0,
                    "recommended_total_heavy_atoms": [25, 38],
                    "recommended_added_heavy_atoms": [19, 32],
                    "recommended_total_mw": [350, 550],
                },
                "vectors": [
                    {
                        "site_id": "F0:C3",
                        "atom_index": 3,
                        "env_label": "aromatic CH",
                        "free_depth": 11.5,
                        "mask_min": 10,
                        "mask_max": 28,
                        "cone_anchors": {
                            "polar_anchors": [
                                {"residue": "MET95", "chain": "A", "atom": "O", "backbone_or_sidechain": "backbone", "distance_A": 5.4}
                            ],
                            "hydrophobic_subpocket": [
                                {"residue": "LEU147", "chain": "A", "atom": "CD1", "distance_A": 6.1}
                            ],
                        },
                        "templates": {"safe": "c12ccccc1.[*{10-28}]", "marker": "*c1ccccc1"},
                    }
                ],
            },
            "candidates": [],
            "warnings": [],
        }

    tool._call_service = fake_call
    res = await tool.execute({"fragment_sdf_refs": [f0], "pocket_pdb_ref": pdb})
    msg = res.to_tool_response()
    assert "Lead-scale budget" in msg
    assert "MET95(A):O [backbone, 5.4 A]" in msg
    assert "LEU147(A) (6.1 A)" in msg
    assert "GenMol growth template for F0:C3" in msg
    assert "F0:C3" in res.metadata["template_refs"]


@pytest.mark.asyncio
async def test_fragment_link_single_fragment_generate_and_honest_wording(storage, monkeypatch):
    f0 = await storage.store("sdf", DUMMY_SDF.encode(), metadata={})
    pdb = await storage.store("pdb", DUMMY_PDB.encode(), metadata={})

    tool = FragmentLinkTool()
    tool._storage = storage

    async def fake_genmol(safe_str, num_molecules=60):
        assert safe_str == "c12ccccc1.[*{10-28}]"
        return [("O=C(Nc1ccccc1)c1ccc(O)cc1", 0.88)], None

    monkeypatch.setattr("api.tools.fragment_link.generate_from_safe", fake_genmol)

    async def fake_call(endpoint, method="POST", json_data=None, timeout=None):
        if endpoint == "/link-geometry":
            return {
                "success": True,
                "pairs": [],
                "candidates": [],
                "growth": {
                    "vectors": [
                        {"site_id": "F0:C3", "templates": {"safe": "c12ccccc1.[*{10-28}]"}}
                    ]
                },
            }
        if endpoint == "/constrained-pose":
            return {
                "success": True,
                "results": [
                    {
                        "smiles": "O=C(Nc1ccccc1)c1ccc(O)cc1",
                        "verified": True,
                        "max_fragment_rmsd": 0.01,
                        "strain": 0.0,
                        "min_protein_distance": 2.65,
                        "num_heavy_atoms": 16,
                        "num_linker_atoms": 10,
                        "buried_heavy_fraction": 0.75,
                        "pocket_polar_contacts": [
                            {"residue": "MET95", "chain": "A", "protein_atom": "O", "distance_A": 2.9}
                        ],
                        "chirality_warning": "fragment(s) [0] stereochemistry did not match",
                        "pose_sdf": DUMMY_SDF,
                    }
                ],
            }
        if endpoint == "/molecule-gates":
            return {
                "success": True,
                "results": [{"smiles": "O=C(Nc1ccccc1)c1ccc(O)cc1", "passed": True, "properties": {}, "failures": []}],
            }
        raise AssertionError(endpoint)

    tool._call_service = fake_call
    res = await tool.execute({"fragment_sdf_refs": [f0], "pocket_pdb_ref": pdb, "generate": True})
    msg = res.to_tool_response()
    assert res.content_type is not ContentType.ERROR
    assert "pinned 1-fragment placement" in msg
    assert "1 polar contact(s) [MET95(A):O 2.9A]" in msg
    assert "75% buried" in msg
    assert "WARNING (chirality)" in msg
    assert "fit 0.01 A" not in msg

