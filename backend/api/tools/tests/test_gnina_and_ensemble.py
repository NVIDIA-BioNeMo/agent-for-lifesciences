# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for pocket altloc ensemble extraction, gnina_rescore, and ensemble_dock."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from api.conversations.candidates import capture_from_result, is_lower_better
from api.graph.workflows.pocket import (
    extract_altloc_ensemble,
    pocket_altlocs,
    select_altloc,
)
from api.jobs.formatting import describe_job
from api.tools.base import ContentType, JobPoll, ToolResult
from api.tools.gnina import (
    EnsembleDockTool,
    GninaRescoreTool,
    _boltzmann_energy,
    _boltzmann_weighted_average,
)

# Synthetic crystal PDB with a disordered gating leucine (LEU 257 altlocs A & B)
# sitting inside a pocket centered at (10, 10, 10).
DUAL_ALTLOC_PDB = """\
ATOM      1  N   ALA A 256       5.000  10.000  10.000  1.00 20.00           N
ATOM      2  CA  ALA A 256       5.500  11.350  10.000  1.00 20.00           C
ATOM      3  C   ALA A 256       7.000  11.450  10.000  1.00 20.00           C
ATOM      4  O   ALA A 256       7.650  10.400  10.000  1.00 20.00           O
ATOM      5  N   LEU A 257       8.000  11.000  10.000  1.00 20.00           N
ATOM      6  CA  LEU A 257       9.400  11.000  10.000  1.00 20.00           C
ATOM      7  C   LEU A 257      10.000  12.300  10.000  1.00 20.00           C
ATOM      8  O   LEU A 257      11.200  12.500  10.000  1.00 20.00           O
ATOM      9  CB ALEU A 257      10.000  10.000  10.000  0.60 22.00           C
ATOM     10  CB BLEU A 257      12.500  10.000  10.000  0.40 24.00           C
ATOM     11  CG ALEU A 257      10.500   9.000  10.500  0.60 22.00           C
ATOM     12  CG BLEU A 257      13.200   9.200  10.800  0.40 24.00           C
END
"""

SAMPLE_POSE_SDF = """\
cmpd_alpha
  RDKit          3D

  2  1  0  0  0  0  0  0  0  0999 V2000
   10.0000   10.0000   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   11.5000   10.0000   10.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
M  END
> <compound_id>
CMPD_ALPHA

> <canonical_smiles>
CC

> <vina_affinity>
-7.80

$$$$
"""


@dataclass
class _FakeMeta:
    reference: str
    format: str


@dataclass
class _FakeArtifact:
    content: str
    metadata: _FakeMeta


class _MemStorage:
    def __init__(self) -> None:
        self._store: dict[str, _FakeArtifact] = {}
        self._counter = 0

    async def store(self, content: str, fmt: str, filename: str = "", description: str = "") -> _FakeMeta:
        self._counter += 1
        ref = f"{fmt}_{self._counter:04d}"
        meta = _FakeMeta(reference=ref, format=fmt)
        self._store[ref] = _FakeArtifact(content=content, metadata=meta)
        return meta

    async def retrieve(self, ref: str) -> _FakeArtifact:
        return self._store[ref]


def test_select_altloc_and_extract_altloc_ensemble():
    info = pocket_altlocs(DUAL_ALTLOC_PDB, center=(10.0, 10.0, 10.0), radius_a=8.0)
    assert info["altlocs"] == ["A", "B"]
    assert "A/LEU257" in info["affected_residues"]
    assert info["mean_occupancy"]["A"] == pytest.approx(0.6)
    assert info["mean_occupancy"]["B"] == pytest.approx(0.4)

    pdb_a = select_altloc(DUAL_ALTLOC_PDB, "A")
    pdb_b = select_altloc(DUAL_ALTLOC_PDB, "B")
    assert "10.000  10.000  10.000" in pdb_a
    assert "12.500  10.000  10.000" not in pdb_a
    assert "12.500  10.000  10.000" in pdb_b
    assert "10.000  10.000  10.000" not in pdb_b

    ensemble = extract_altloc_ensemble(DUAL_ALTLOC_PDB, center=(10.0, 10.0, 10.0), radius_a=8.0)
    assert [c["altloc"] for c in ensemble] == ["A", "B"]
    assert ensemble[0]["pdb_text"] != ensemble[1]["pdb_text"]
    assert "A/LEU257" in ensemble[0]["affected_residues"]


def test_boltzmann_ensemble_math():
    # Equal energies -> identical Boltzmann average
    assert _boltzmann_energy([-8.0, -8.0]) == pytest.approx(-8.0, abs=1e-4)
    # Strongly favorable conformer (-10) dominates weak conformer (-5)
    e_boltz = _boltzmann_energy([-10.0, -5.0])
    assert -10.0 < e_boltz < -9.4
    # Weighted CNN_VS follows low-energy conformer
    w_vs = _boltzmann_weighted_average([6.0, 2.0], [-10.0, -5.0])
    assert w_vs > 5.95


@pytest.mark.asyncio
async def test_gnina_rescore_tool_and_candidate_capture():
    storage = _MemStorage()
    rec_meta = await storage.store(DUAL_ALTLOC_PDB, "pdb")
    poses_meta = await storage.store(SAMPLE_POSE_SDF, "sdf")

    tool = GninaRescoreTool()
    tool._storage = storage

    fake_resp = {
        "success": True,
        "poses": [
            {
                "pose_index": 0,
                "name": "cmpd_alpha",
                "compound_id": "CMPD_ALPHA",
                "cnn_score": 0.85,
                "cnn_affinity": 7.2,
                "cnn_vs": 6.12,
                "cnn_variance": 0.14,
                "minimized_affinity": -7.65,
                "vina_affinity": -7.80,
                "rmsd_from_input": 0.0,
            }
        ],
        "rescored_sdf": SAMPLE_POSE_SDF,
        "gpu_accelerated": True,
        "warnings": [],
    }

    with patch.object(tool, "_post_rescore", new=AsyncMock(return_value=fake_resp)):
        res = await tool.execute(
            {
                "receptor_ref": rec_meta.reference,
                "poses_ref": poses_meta.reference,
                "cnn_model": "default",
                "minimize": False,
            }
        )

    assert res.content_type == ContentType.TEXT
    assert res.metadata["top_cnn_vs"] == pytest.approx(6.12)
    assert res.metadata["gpu_accelerated"] is True
    assert res.metadata["poses_ref"].startswith("sdf_")
    assert res.metadata["scores_ref"].startswith("csv_")

    # Candidate ledger capture
    rows = capture_from_result("gnina_rescore", res)
    assert len(rows) == 1
    assert rows[0]["smiles"] == "CC"
    assert rows[0]["scores"]["cnn_vs"] == pytest.approx(6.12)
    assert rows[0]["scores"]["cnn_variance"] == pytest.approx(0.14)
    assert is_lower_better("cnn_variance") is True
    assert is_lower_better("cnn_vs") is False

    # Formatting for completed GninaRescore job
    msg = describe_job(
        {
            "id": "job_1",
            "job_type": "GninaRescore",
            "status": "completed",
            "result": res.metadata,
        }
    )
    assert "GNINA rescored 1 pose(s)" in msg
    assert "Top CNN_VS: 6.120" in msg


@pytest.mark.asyncio
async def test_ensemble_dock_auto_altlocs_and_gnina_rescore(monkeypatch):
    monkeypatch.setenv("GNINA_SERVICE_URL", "http://gnina:8000")
    storage = _MemStorage()
    rec_meta = await storage.store(DUAL_ALTLOC_PDB, "pdb")

    tool = EnsembleDockTool()
    tool._storage = storage

    call_idx = {"n": 0}

    async def fake_vina(payload: dict[str, Any]) -> dict[str, Any]:
        call_idx["n"] += 1
        # Altloc A gives -7.0 kcal/mol; altloc B opens the pocket and gives -9.5 kcal/mol
        aff = -7.0 if call_idx["n"] == 1 else -9.5
        return {
            "success": True,
            "results": [
                {
                    "name": "lig_0",
                    "smiles": "c1ccccc1",
                    "success": True,
                    "affinity_kcal_mol": aff,
                    "pose_sdf": SAMPLE_POSE_SDF,
                }
            ],
        }

    g_idx = {"n": 0}

    async def fake_gnina(payload: dict[str, Any]) -> dict[str, Any]:
        g_idx["n"] += 1
        return {
            "success": True,
            "poses": [
                {
                    "pose_index": 0,
                    "cnn_score": 0.50 if g_idx["n"] == 1 else 0.90,
                    "cnn_affinity": 5.5 if g_idx["n"] == 1 else 8.0,
                    "cnn_vs": 2.75 if g_idx["n"] == 1 else 7.20,
                    "cnn_variance": 0.30 if g_idx["n"] == 1 else 0.12,
                }
            ],
        }

    with (
        patch.object(tool, "_post_vina_library", side_effect=fake_vina),
        patch.object(tool, "_post_gnina_rescore", side_effect=fake_gnina),
    ):
        res = await tool.execute(
            {
                "receptor_ref": rec_meta.reference,
                "auto_altlocs": True,
                "center_x": 10.0,
                "center_y": 10.0,
                "center_z": 10.0,
                "ligand_smiles": ["c1ccccc1"],
                "rescore_gnina": True,
                "aggregation": "boltzmann",
            }
        )

    assert res.content_type == ContentType.TEXT
    assert len(res.metadata["conformers"]) == 2
    assert [c["altloc"] for c in res.metadata["conformers"]] == ["A", "B"]
    hit = res.metadata["top_hits"][0]
    assert hit["best_conformer"] == "altloc_B"
    assert hit["best_affinity_kcal_mol"] == pytest.approx(-9.5)
    assert hit["conformer_spread_kcal"] == pytest.approx(2.5)
    assert hit["cnn_vs"] > 6.9  # Boltzmann-weighted heavily toward altloc_B (-9.5)

    # Async job_status capture into Candidate Ledger
    captured = capture_from_result(
        "job_status",
        ToolResult.text(
            "done",
            metadata={"status": "completed", "job_type": "EnsembleDock", "result": res.metadata},
        ),
    )
    assert len(captured) == 1
    assert captured[0]["origin"] == "ensemble_dock"
    assert captured[0]["scores"]["cnn_vs"] > 6.9


@pytest.mark.asyncio
async def test_gnina_dock_tool_is_gated_and_stores_poses_and_scores(monkeypatch):
    from api.tools.gnina import GninaDockTool
    from api.tools.packs import CORE_TOOL_NAMES, GATED_PACK_TOOL_NAMES
    from api.tools.rcsb import FetchAndCleanPdbTool

    assert "gnina_dock" not in CORE_TOOL_NAMES
    assert "gnina_dock" in GATED_PACK_TOOL_NAMES
    # Verify keep_metals schema option is exposed on FetchAndCleanPdbTool
    rcsb_props = FetchAndCleanPdbTool().get_schema()["function"]["parameters"]["properties"]
    assert "keep_metals" in rcsb_props

    storage = _MemStorage()
    rec_meta = await storage.store(DUAL_ALTLOC_PDB, "pdb", filename="rec.pdb")
    lig_meta = await storage.store(SAMPLE_POSE_SDF, "sdf", filename="lig.sdf")
    tool = GninaDockTool()
    tool.set_storage(storage)

    async def fake_dock(payload: dict[str, Any]) -> dict[str, Any]:
        assert payload["cnn_scoring"] == "refinement"
        assert payload["flex_residues"] == ["A:100"]
        return {
            "success": True,
            "docked_sdf": SAMPLE_POSE_SDF,
            "gpu_accelerated": False,
            "poses": [
                {
                    "pose_index": 0,
                    "name": "pose_0",
                    "compound_id": "CMPD_1",
                    "cnn_score": 0.88,
                    "cnn_affinity": 7.5,
                    "cnn_vs": 6.60,
                    "cnn_variance": 0.11,
                    "minimized_affinity": -8.2,
                }
            ],
        }

    with patch.object(tool, "_post_dock", side_effect=fake_dock):
        res = await tool.execute(
            {
                "receptor_ref": rec_meta.reference,
                "ligand_ref": lig_meta.reference,
                "center_x": 10.0,
                "center_y": 10.0,
                "center_z": 10.0,
                "cnn_scoring": "refinement",
                "flex_residues": ["A:100"],
            }
        )

    assert res.content_type == ContentType.DATA_REFERENCE
    assert res.metadata["num_poses"] == 1
    assert res.metadata["poses_ref"].startswith("sdf_")
    assert res.metadata["scores_ref"].startswith("csv_")


@pytest.mark.asyncio
async def test_ensemble_dock_forwards_num_modes_and_rescues_pose_2_by_cnn_vs(monkeypatch):
    monkeypatch.setenv("GNINA_SERVICE_URL", "http://gnina:8000")
    storage = _MemStorage()
    rec_meta = await storage.store(DUAL_ALTLOC_PDB, "pdb", filename="rec.pdb")
    tool = EnsembleDockTool()
    tool.set_storage(storage)

    captured_num_modes: list[int] = []

    async def fake_vina(payload: dict[str, Any]) -> dict[str, Any]:
        captured_num_modes.append(payload.get("num_modes"))
        return {
            "success": True,
            "results": [
                {
                    "name": "lig_0",
                    "smiles": "c1ccccc1",
                    "success": True,
                    "best_affinity": -8.5,
                    "poses": [
                        {"rank": 1, "affinity": -8.5, "sdf": SAMPLE_POSE_SDF},
                        {"rank": 2, "affinity": -7.8, "sdf": SAMPLE_POSE_SDF.replace("10.0000", "10.5000")},
                    ],
                }
            ],
        }

    async def fake_gnina(payload: dict[str, Any]) -> dict[str, Any]:
        # Must receive BOTH modes (pose 1 and pose 2)
        assert payload["ligands_sdf"].count("$$$$") == 2
        return {
            "success": True,
            "poses": [
                {"pose_index": 0, "cnn_score": 0.30, "cnn_affinity": 5.0, "cnn_vs": 1.50, "cnn_variance": 0.4},
                {"pose_index": 1, "cnn_score": 0.92, "cnn_affinity": 8.0, "cnn_vs": 7.36, "cnn_variance": 0.1},
            ],
        }

    with (
        patch.object(tool, "_post_vina_library", side_effect=fake_vina),
        patch.object(tool, "_post_gnina_rescore", side_effect=fake_gnina),
    ):
        res = await tool.execute(
            {
                "receptor_refs": [rec_meta.reference],
                "center_x": 10.0,
                "center_y": 10.0,
                "center_z": 10.0,
                "ligand_smiles": ["c1ccccc1"],
                "rescore_gnina": True,
            }
        )

    assert captured_num_modes == [5]
    assert res.content_type == ContentType.TEXT
    hit = res.metadata["top_hits"][0]
    # Pose #2 (CNN_VS=7.36) rescued over Vina Pose #1 (CNN_VS=1.50)!
    assert hit["cnn_vs"] == pytest.approx(7.36)
    assert hit["affinity_kcal_mol"] == pytest.approx(-7.8)
