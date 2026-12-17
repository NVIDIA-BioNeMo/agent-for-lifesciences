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

"""vina_dock keeps the docked pose as a whole molecule, for MD."""

import pytest

from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import DataStorageService
from api.tools.base import _session_id_ctx, _storage_ctx
from api.tools.vina import VinaDockTool

SESSION = "sess_dock"
RECEPTOR = (
    "ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00  0.00           N\n"
    "ATOM      2  CA  ALA A   1      11.400  10.000  10.000  1.00  0.00           C\n"
    "ATOM      3  CA  GLY Z   2      14.000  10.000  10.000  1.00  0.00           C\n"
    "END\n"
)
POSE_PDBQT = (
    "MODEL 1\n"
    "REMARK VINA RESULT:    -5.1      0.000      0.000\n"
    "ATOM      1  C   UNL     1      12.000  12.000  12.000  1.00  0.00     0.000 C \n"
    "ATOM      2  O   UNL     1      13.200  12.000  12.000  1.00  0.00    -0.300 OA\n"
    "ENDMDL\n"
)
POSE_SDF = "methanol\n  RDKit          3D\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n$$$$\n"


@pytest.fixture
def storage():
    scoped = SessionScopedStorage(DataStorageService(repository=InMemoryDataArtifactRepository()), SESSION)
    token, session_token = _storage_ctx.set(scoped), _session_id_ctx.set(SESSION)
    yield scoped
    _storage_ctx.reset(token)
    _session_id_ctx.reset(session_token)


async def _dock(storage, monkeypatch, pose):
    receptor = await storage.store("pdb", RECEPTOR.encode())
    ligand = await storage.store("sdf", POSE_SDF.encode())
    tool = VinaDockTool()

    async def fake_service(**kwargs):
        return {"success": True, "poses": [pose], "best_affinity": -5.1, "engine": "vina",
                "execution_time_ms": 10, "docking_mode": "flexible"}

    monkeypatch.setattr(tool, "_call_service", fake_service)
    result = await tool.execute({"receptor_pdb_ref": receptor, "ligand_sdf_ref": ligand, "center_x": 12,
                                 "center_y": 12, "center_z": 12})
    return result, receptor, ligand


@pytest.mark.asyncio
async def test_the_best_pose_is_stored_as_sdf_and_named_for_md(storage, monkeypatch):
    result, receptor, ligand = await _dock(storage, monkeypatch, {"rank": 1, "affinity": -5.1, "pdbqt": POSE_PDBQT,
                                                                  "sdf": POSE_SDF})

    metadata = result.metadata
    pose_sdf_ref = metadata["pose_sdf_ref"]
    assert pose_sdf_ref.startswith("sdf_") and await storage.retrieve(pose_sdf_ref) == POSE_SDF.encode()
    _, pose_meta = await storage.retrieve_with_metadata(pose_sdf_ref)
    assert pose_meta["role"] == "docked_pose" and pose_meta["receptor_ref"] == receptor
    assert pose_meta["ligand_ref"] == ligand and pose_meta["affinity_kcal_mol"] == -5.1
    assert f"ligand_refs=['{pose_sdf_ref}']" in metadata["message"]
    # The receptor already has a chain Z, so the ligand went on another chain, and the metadata says which.
    assert metadata["ligand_chain"] != "Z" and f"chain {metadata['ligand_chain']}" in metadata["message"]


@pytest.mark.asyncio
async def test_a_pose_that_could_not_be_rebuilt_still_docks(storage, monkeypatch):
    result, _, _ = await _dock(storage, monkeypatch, {"rank": 1, "affinity": -5.1, "pdbqt": POSE_PDBQT, "sdf": None})
    assert result.metadata["pose_sdf_ref"] is None and "ligand_refs" not in result.metadata["message"]


@pytest.mark.asyncio
async def test_vina_dock_passes_str_to_posebusters_and_stores_all_poses_sdf_ref(storage, monkeypatch):
    """vina_dock must pass decoded str (not bytes) to PoseBusters and store all poses when >1."""
    receptor = await storage.store("pdb", RECEPTOR.encode())
    ligand = await storage.store("sdf", POSE_SDF.encode())
    tool = VinaDockTool()

    async def fake_service(**kwargs):
        return {
            "success": True,
            "poses": [
                {"rank": 1, "affinity": -7.4, "pdbqt": POSE_PDBQT, "sdf": POSE_SDF},
                {"rank": 2, "affinity": -6.8, "pdbqt": POSE_PDBQT, "sdf": POSE_SDF},
            ],
            "best_affinity": -7.4,
            "engine": "vina",
            "execution_time_ms": 12,
            "docking_mode": "flexible",
        }

    captured: dict = {}

    async def fake_validate(receptor_pdb, ligands, **kwargs):
        assert isinstance(receptor_pdb, str), f"expected str, got {type(receptor_pdb)}"
        captured["called"] = True
        return {
            "success": True,
            "total": 1,
            "passed": 1,
            "failed": 0,
            "results": [
                {
                    "name": ligands[0]["name"],
                    "passes_all": True,
                    "failed_checks": [],
                    "min_protein_ligand_distance_a": 3.05,
                    "worst_clash": None,
                }
            ],
        }

    monkeypatch.setattr(tool, "_call_service", fake_service)
    monkeypatch.setattr("api.tools.pose_validation.validate_docked_poses", fake_validate)

    result = await tool.execute(
        {
            "receptor_pdb_ref": receptor,
            "ligand_sdf_ref": ligand,
            "center_x": 12,
            "center_y": 12,
            "center_z": 12,
        }
    )
    assert captured.get("called") is True
    assert "PoseBusters geometry validation: PASSED" in result.metadata["message"]
    assert result.metadata["pose_validation"]["passes_all"] is True
    all_ref = result.metadata["all_poses_sdf_ref"]
    assert all_ref and all_ref.startswith("sdf_")
    assert all_ref in result.metadata["message"]
    all_sdf_text = (await storage.retrieve(all_ref)).decode("utf-8")
    assert all_sdf_text.count("$$$$") == 2
    assert "> <pose_rank>\n1" in all_sdf_text
    assert "> <pose_rank>\n2" in all_sdf_text


@pytest.mark.asyncio
async def test_vina_dock_all_poses_sdf_preserves_leading_blank_ctab_title_line(storage, monkeypatch):
    """RDKit MolToMolBlock() starts with a blank title line; all_poses_sdf_ref must preserve it so GNINA/OpenBabel parse every pose."""
    blank_title_sdf = (
        "\n"
        "     RDKit          3D\n"
        "\n"
        "  1  0  0  0  0  0  0  0  0  0999 V2000\n"
        "   12.0000   12.0000   12.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "M  END\n"
    )
    receptor = await storage.store("pdb", RECEPTOR.encode())
    ligand = await storage.store("sdf", blank_title_sdf.encode())
    tool = VinaDockTool()

    async def fake_service(**kwargs):
        return {
            "success": True,
            "poses": [
                {"rank": 1, "affinity": -7.4, "pdbqt": POSE_PDBQT, "sdf": blank_title_sdf},
                {"rank": 2, "affinity": -6.8, "pdbqt": POSE_PDBQT, "sdf": blank_title_sdf},
            ],
            "best_affinity": -7.4,
            "engine": "vina",
            "execution_time_ms": 12,
            "docking_mode": "flexible",
        }

    async def fake_validate(receptor_pdb, ligands, **kwargs):
        return {"success": True, "total": 1, "passed": 1, "failed": 0, "results": [{"name": "LIG", "passes_all": True, "failed_checks": []}]}

    monkeypatch.setattr(tool, "_call_service", fake_service)
    monkeypatch.setattr("api.tools.pose_validation.validate_docked_poses", fake_validate)

    result = await tool.execute(
        {
            "receptor_pdb_ref": receptor,
            "ligand_sdf_ref": ligand,
            "center_x": 12,
            "center_y": 12,
            "center_z": 12,
        }
    )
    all_sdf_text = (await storage.retrieve(result.metadata["all_poses_sdf_ref"])).decode("utf-8")
    # Split into records and verify each starts with the blank title line followed by RDKit header
    records = [r for r in all_sdf_text.split("$$$$\n") if r.strip()]
    assert len(records) == 2
    for rec in records:
        lines = rec.splitlines()
        assert lines[0] == "", f"Blank CTAB title line was stripped! lines[:4]={lines[:4]}"
        assert "RDKit" in lines[1], f"CTAB program line shifted! lines[:4]={lines[:4]}"
        assert "V2000" in lines[3], f"CTAB counts line shifted! lines[:4]={lines[:4]}"
