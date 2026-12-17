# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Phase 2 MD analysis tools (md_gist, md_gist_compare, md_interactions) and CCP4/MTZ/DX storage types."""

from __future__ import annotations

import base64
from typing import Any

import pytest

from api.storage.blobs import ALWAYS_BLOB_TYPES
from api.storage.datatypes import DataType, is_text_type, resolve
from api.storage.downloads import download_format
from api.tools.md_analysis import MdGistCompareTool, MdGistTool, MdInteractionsTool


class _FakeStorage:
    def __init__(self) -> None:
        self._items: dict[str, bytes] = {}
        self._meta: dict[str, dict[str, Any]] = {}
        self._n = 0

    async def store(self, data_type: str, content: bytes | str, metadata: dict | None = None, **kwargs) -> str:
        self._n += 1
        ref = f"{data_type}_{self._n:08x}"
        self._items[ref] = content if isinstance(content, bytes) else content.encode("utf-8")
        self._meta[ref] = dict(metadata or {})
        return ref

    async def retrieve(self, ref: str) -> bytes:
        if ref not in self._items:
            from api.storage.service import ArtifactNotFoundError
            raise ArtifactNotFoundError(ref)
        return self._items[ref]


def test_map_and_mtz_datatypes_registered():
    assert resolve("mtz") == DataType.MTZ
    assert resolve("ccp4") == DataType.CCP4
    assert resolve("mrc") == DataType.CCP4
    assert resolve("map") == DataType.CCP4
    assert resolve("dx") == DataType.DX
    assert not is_text_type(DataType.MTZ)
    assert not is_text_type(DataType.CCP4)
    assert is_text_type(DataType.DX)
    assert "mtz" in ALWAYS_BLOB_TYPES
    assert "ccp4" in ALWAYS_BLOB_TYPES
    assert download_format("ccp4").extension == "ccp4"
    assert download_format("mtz").extension == "mtz"
    assert download_format("dx").extension == "dx"


@pytest.mark.asyncio
async def test_md_gist_stores_ccp4_dx_and_sites():
    storage = _FakeStorage()
    top_ref = await storage.store("pdb", "ATOM      1  CA  ALA A   1       0.0   0.0   0.0  1.00 10.00           C\nEND\n")
    traj_ref = await storage.store("xtc", b"fake-xtc-bytes")

    tool = MdGistTool()
    tool.set_storage(storage)

    fake_ccp4 = b"\x00" * 1024 + b"\x00\x00\x80\x3f"

    async def _fake_post(payload):
        assert payload["water_model"] == "tip3pfb"
        assert payload["trajectory_format"] == "xtc"
        return {
            "success": True,
            "engine": "mdtraj_gist",
            "water_model": "tip3pfb",
            "eww_bulk_kcal_mol": -9.95,
            "origin_a": [-8.0, -8.0, -8.0],
            "spacing_a": 0.5,
            "grid_shape": [32, 32, 32],
            "dG_ccp4_base64": base64.b64encode(fake_ccp4).decode("ascii"),
            "dG_dx": "object 1 class gridpositions counts 2 2 2\n",
            "sites": [
                {
                    "site_id": "W1",
                    "classification": "unhappy",
                    "x": 1.0, "y": 2.0, "z": 3.0,
                    "gO_max": 4.5,
                    "dE_sw_kcal_mol": 1.2, "dE_ww_kcal_mol": 0.9, "dE_tot_kcal_mol": 2.1,
                    "minus_TdS_trans_kcal_mol": 0.6, "minus_TdS_orient_kcal_mol": 0.4,
                    "minus_TdS_tot_kcal_mol": 1.0, "dG_kcal_mol": 3.1,
                }
            ],
        }

    tool._post_gist = _fake_post  # type: ignore[method-assign]
    result = await tool.execute(
        {
            "topology_ref": top_ref,
            "trajectory_ref": traj_ref,
            "center_x": 0.0,
            "center_y": 0.0,
            "center_z": 0.0,
        }
    )
    assert result.content_type.value == "text"
    assert result.metadata["dG_ccp4_ref"].startswith("ccp4_")
    assert result.metadata["dG_dx_ref"].startswith("dx_")
    assert result.metadata["unhappy_count"] == 1
    assert await storage.retrieve(result.metadata["dG_ccp4_ref"]) == fake_ccp4


@pytest.mark.asyncio
async def test_md_gist_compare_stores_ddg_ccp4():
    storage = _FakeStorage()
    on_ref = await storage.store("ccp4", b"on-map")
    off_ref = await storage.store("ccp4", b"off-map")

    tool = MdGistCompareTool()
    tool.set_storage(storage)

    async def _fake_compare(payload):
        return {
            "success": True,
            "pocket_aligned": True,
            "ddg_threshold_kcal_mol": 1.5,
            "ddG_ccp4_base64": base64.b64encode(b"ddg-map-bytes").decode("ascii"),
            "hotspots": [
                {
                    "hotspot_id": "H1",
                    "selectivity_cue": "displace_in_on_target",
                    "x": 1.5, "y": 2.5, "z": 3.5,
                    "ddG_kcal_mol": 2.8,
                    "dG_on_kcal_mol": 2.3,
                    "dG_off_kcal_mol": -0.5,
                }
            ],
        }

    tool._post_compare = _fake_compare  # type: ignore[method-assign]
    result = await tool.execute({"on_target_ccp4_ref": on_ref, "off_target_ccp4_ref": off_ref})
    assert result.content_type.value == "text"
    assert result.metadata["ddG_ccp4_ref"].startswith("ccp4_")
    assert result.metadata["pocket_aligned"] is True
    assert "displace_in_on_target" in result.data


@pytest.mark.asyncio
async def test_md_interactions_stores_json_and_summarizes_bridges():
    storage = _FakeStorage()
    top_ref = await storage.store("pdb", "ATOM ...\n")
    traj_ref = await storage.store("dcd", b"dcd-bytes")

    tool = MdInteractionsTool()
    tool.set_storage(storage)

    async def _fake_interactions(payload):
        assert payload["trajectory_format"] == "dcd"
        return {
            "success": True,
            "engine": "prolif",
            "ligand_resname": "LIG",
            "frames_analyzed": 100,
            "residue_contacts": [
                {"residue": "ASP101", "interactions": {"HBDonor": 0.85, "Hydrophobic": 0.40}},
            ],
            "water_bridges": [
                {"residue": "LYS72", "occupancy": 0.65, "frames": 65, "total_frames": 100},
            ],
        }

    tool._post_interactions = _fake_interactions  # type: ignore[method-assign]
    result = await tool.execute({"topology_ref": top_ref, "trajectory_ref": traj_ref})
    assert result.content_type.value == "text"
    assert "ASP101" in result.data
    assert "LYS72 <-> HOH <-> LIG" in result.data
    assert result.metadata["report_ref"].startswith("json_")


class _FakePresignStorage(_FakeStorage):
    """Fake storage with blob-store presigned GET URLs enabled."""

    def __init__(self) -> None:
        super().__init__()
        self.blobs = object()

    def presign_get(self, ref: str, expires_s: int = 900) -> str:
        return f"http://seaweedfs:8333/aevom-blobs/{ref}?expires={expires_s}"


@pytest.mark.asyncio
async def test_md_gist_streams_presigned_trajectory_and_prmtop_urls():
    storage = _FakePresignStorage()
    top_ref = await storage.store("pdb", "ATOM      1  CA  ALA A   1       0.0   0.0   0.0  1.00 10.00           C\nEND\n")
    traj_ref = await storage.store("xtc", b"huge-xtc-blob")
    prmtop_ref = await storage.store("text", "%VERSION  VERSION_STAMP = V0001.000\n")

    tool = MdGistTool()
    tool.set_storage(storage)
    captured: dict = {}
    fake_ccp4 = b"\x00" * 1024 + b"\x00\x00\x80\x3f"

    async def _fake_post(payload):
        captured.update(payload)
        return {
            "success": True,
            "engine": "mdtraj_parmed_ff_gist",
            "enthalpy_mode": "forcefield",
            "warnings": [],
            "water_model": "tip3pfb",
            "eww_bulk_kcal_mol": -9.95,
            "origin_a": [0.0, 0.0, 0.0],
            "spacing_a": 0.5,
            "dG_ccp4_base64": base64.b64encode(fake_ccp4).decode("ascii"),
            "dG_dx": "object 1 class gridpositions counts 2 2 2\n",
            "sites": [],
        }

    tool._post_gist = _fake_post  # type: ignore[method-assign]
    result = await tool.execute(
        {
            "topology_ref": top_ref,
            "trajectory_ref": traj_ref,
            "prmtop_ref": prmtop_ref,
            "center_x": 0.0,
            "center_y": 0.0,
            "center_z": 0.0,
        }
    )
    assert result.content_type.value == "text"
    assert "trajectory_url" in captured
    assert captured["trajectory_url"].startswith("http://seaweedfs:8333/")
    assert "trajectory_base64" not in captured
    assert captured["prmtop_url"].startswith("http://seaweedfs:8333/")
    assert "prmtop_text" not in captured
    assert result.metadata["enthalpy_mode"] == "forcefield"


@pytest.mark.asyncio
async def test_md_interactions_streams_presigned_url_and_forwards_ligand_sdf():
    storage = _FakePresignStorage()
    top_ref = await storage.store("pdb", "ATOM ...\n")
    traj_ref = await storage.store("xtc", b"huge-xtc-blob")
    sdf_ref = await storage.store("sdf", "LIG\n  RDKit\n\n  0  0  0\nM  END\n$$$$\n")

    tool = MdInteractionsTool()
    tool.set_storage(storage)
    captured: dict = {}

    async def _fake_interactions(payload):
        captured.update(payload)
        return {
            "success": True,
            "engine": "prolif",
            "ligand_resname": "LIG",
            "frames_analyzed": 20,
            "warnings": [],
            "residue_contacts": [],
            "water_bridges": [],
        }

    tool._post_interactions = _fake_interactions  # type: ignore[method-assign]
    result = await tool.execute(
        {
            "topology_ref": top_ref,
            "trajectory_ref": traj_ref,
            "ligand_sdf_ref": sdf_ref,
        }
    )
    assert result.content_type.value == "text"
    assert captured["trajectory_url"].startswith("http://seaweedfs:8333/")
    assert "trajectory_base64" not in captured
    assert "M  END" in captured["ligand_sdf"]
