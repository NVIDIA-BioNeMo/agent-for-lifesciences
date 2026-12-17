# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Phase 3 crystallography density validation, Mol* volume scenes, paralog alignment, and binary upload inference."""

from __future__ import annotations

import base64
from typing import Any

import pytest

from api.artifacts.infer import infer_data_type
from api.storage.datatypes import DataType
from api.tools.density import (
    CompareParalogPocketsTool,
    ValidateDensityTool,
    VisualizeDensityTool,
)


class _FakeStorage:
    def __init__(self) -> None:
        self._items: dict[str, bytes] = {}
        self._n = 0

    async def store(self, data_type: str, content: bytes | str, metadata: dict | None = None, **kwargs) -> str:
        self._n += 1
        ref = f"{data_type}_{self._n:08x}"
        self._items[ref] = content if isinstance(content, bytes) else content.encode("utf-8")
        return ref

    async def retrieve(self, ref: str) -> bytes:
        if ref not in self._items:
            from api.storage.service import ArtifactNotFoundError
            raise ArtifactNotFoundError(ref)
        return self._items[ref]


def test_infer_mtz_ccp4_dx_by_filename_and_magic_bytes():
    assert infer_data_type(None, "data.mtz", b"raw")[0] == DataType.MTZ
    assert infer_data_type(None, "2fofc.ccp4", b"raw")[0] == DataType.CCP4
    assert infer_data_type(None, "gist.mrc", b"raw")[0] == DataType.CCP4
    assert infer_data_type(None, "gist.dx", b"raw")[0] == DataType.DX
    assert infer_data_type(None, None, b"MTZ \x00\x00\x00\x00")[0] == DataType.MTZ
    ccp4_hdr = bytearray(256)
    ccp4_hdr[208:212] = b"MAP "
    assert infer_data_type(None, None, bytes(ccp4_hdr))[0] == DataType.CCP4
    assert infer_data_type(None, None, b"object 1 class gridpositions counts 4 4 4\n")[0] == DataType.DX


@pytest.mark.asyncio
async def test_validate_density_stores_cropped_ccp4_and_reports_qc():
    storage = _FakeStorage()
    pdb_ref = await storage.store("pdb", "ATOM      1  CA  ALA A   1       0.0   0.0   0.0  1.00 15.00           C\nEND\n")
    mtz_ref = await storage.store("mtz", b"MTZ fake-reflections")

    tool = ValidateDensityTool()
    tool.set_storage(storage)

    async def _fake_post(payload: dict[str, Any]) -> dict[str, Any]:
        assert payload["mtz_base64"] is not None
        return {
            "success": True,
            "verdict": "CAUTION",
            "resolution_a": 1.85,
            "mtz_columns_used": {"2fofc": ["2FOFCWT", "PH2FOFCWT"], "fofc": ["FOFCWT", "PHFOFCWT"]},
            "ligand": {
                "chain": "A", "resname": "LIG", "resnum": 301,
                "num_heavy_atoms": 14, "rscc": 0.78, "rsr": 0.21,
                "mean_b_factor": 42.0, "pocket_mean_b_factor": 22.0, "b_factor_ratio": 1.91,
                "low_density_atoms": ["C12"], "atoms": [],
            },
            "pocket_center": [1.0, 2.0, 3.0],
            "pocket_residues": [],
            "difference_peaks": [{"kind": "positive_unmodeled", "sigma": 4.1, "x": 2.0, "y": 2.0, "z": 3.0}],
            "warnings": ["Low ligand RSCC (0.78 < 0.80)", "Elevated ligand B-factor ratio (1.91x)"],
            "two_fofc_ccp4_base64": base64.b64encode(b"2fofc-bytes").decode("ascii"),
            "fofc_ccp4_base64": base64.b64encode(b"fofc-bytes").decode("ascii"),
        }

    tool._post_validate = _fake_post  # type: ignore[method-assign]
    res = await tool.execute({"structure_ref": pdb_ref, "mtz_ref": mtz_ref})
    assert res.content_type.value == "text"
    assert "CAUTION" in res.data
    assert res.metadata["two_fofc_ref"].startswith("ccp4_")
    assert res.metadata["fofc_ref"].startswith("ccp4_")
    assert await storage.retrieve(res.metadata["two_fofc_ref"]) == b"2fofc-bytes"


@pytest.mark.asyncio
async def test_visualize_density_emits_molstar_scene_with_presets():
    storage = _FakeStorage()
    pdb_ref = await storage.store("pdb", "ATOM      1  CA  ALA A   1       0.0   0.0   0.0  1.00 10.00           C\nEND\n")
    m1 = await storage.store("ccp4", b"fake-2fofc")
    m2 = await storage.store("ccp4", b"fake-gist")

    tool = VisualizeDensityTool()
    tool.set_storage(storage)
    res = await tool.execute(
        {
            "structure_ref": pdb_ref,
            "maps": [
                {"ref": m1, "kind": "2fofc"},
                {"ref": m2, "kind": "gist"},
            ],
            "focus_center": [1.0, 2.0, 3.0],
        }
    )
    assert res.content_type.value == "text"
    (event,) = res.metadata["visualization_events"]
    assert event["type"] == "visualize_density"
    assert len(event["maps"]) == 2
    assert event["maps"][0]["isovalues"][0]["type"] == "relative"
    assert event["maps"][1]["isovalues"][0]["type"] == "absolute"
    assert event["maps"][0]["data_base64"] == base64.b64encode(b"fake-2fofc").decode("ascii")


@pytest.mark.asyncio
async def test_compare_paralog_pockets_aligns_and_detects_substitutions():
    storage = _FakeStorage()
    on_pdb = "\n".join([
        "ATOM      1  CA  VAL A  10       0.000   0.000   0.000  1.00 10.00           C",
        "ATOM      2  CA  THR A  11       3.800   0.000   0.000  1.00 10.00           C",
        "ATOM      3  CA  ALA A  12       3.800   3.800   0.000  1.00 10.00           C",
        "ATOM      4  CA  ASP A  13       0.000   3.800   0.000  1.00 10.00           C",
        "END",
    ])
    # Off-target translated by (+20, -10, +5) with THR11 -> MET11 gatekeeper substitution
    off_pdb = "\n".join([
        "ATOM      1  CA  VAL A  10      20.000 -10.000   5.000  1.00 10.00           C",
        "ATOM      2  CA  MET A  11      23.800 -10.000   5.000  1.00 10.00           C",
        "ATOM      3  CA  ALA A  12      23.800  -6.200   5.000  1.00 10.00           C",
        "ATOM      4  CA  ASP A  13      20.000  -6.200   5.000  1.00 10.00           C",
        "END",
    ])
    on_ref = await storage.store("pdb", on_pdb)
    off_ref = await storage.store("pdb", off_pdb)
    ddg_ref = await storage.store("ccp4", b"diff-gist-bytes")

    tool = CompareParalogPocketsTool()
    tool.set_storage(storage)
    res = await tool.execute(
        {
            "on_target_ref": on_ref,
            "off_target_ref": off_ref,
            "ddg_ccp4_ref": ddg_ref,
            "pocket_center": [1.9, 1.9, 0.0],
            "pocket_radius_a": 8.0,
        }
    )
    assert res.content_type.value == "text"
    assert res.metadata["pocket_ca_rmsd_a"] < 0.01
    assert res.metadata["divergent_count"] == 1
    assert res.metadata["conserved_count"] == 3
    assert "THR11 -> A:MET11" in res.data
    (event,) = res.metadata["visualization_events"]
    assert event["type"] == "visualize_density"
    assert len(event["overlay_structures"]) == 1
    assert event["highlight_residues"] == [{"chain": "A", "resnum": 11}]
    assert len(event["maps"]) == 1


@pytest.mark.asyncio
async def test_compare_paralog_pockets_offset_numbering_uses_sequence_alignment():
    """Offset-numbered paralogs (e.g. +1 residue shift) must align via sequence, not resseq."""
    storage = _FakeStorage()
    resnames_on = ["VAL", "LEU", "GLY", "TYR", "PHE", "ALA", "ASP", "SER"]
    # Off-target has +1 residue number offset and a single true substitution TYR13 -> PHE14
    resnames_off = ["VAL", "LEU", "GLY", "PHE", "PHE", "ALA", "ASP", "SER"]
    on_lines = [
        f"ATOM  {i+1:5d}  CA  {rn} A{10+i:4d}    {i*3.8:8.3f}   0.000   0.000  1.00 10.00           C"
        for i, rn in enumerate(resnames_on)
    ] + ["END"]
    off_lines = [
        f"ATOM  {i+1:5d}  CA  {rn} A{11+i:4d}    {20.0 + i*3.8:8.3f}  -5.000   3.000  1.00 10.00           C"
        for i, rn in enumerate(resnames_off)
    ] + ["END"]
    on_ref = await storage.store("pdb", "\n".join(on_lines))
    off_ref = await storage.store("pdb", "\n".join(off_lines))

    tool = CompareParalogPocketsTool()
    tool.set_storage(storage)
    res = await tool.execute(
        {
            "on_target_ref": on_ref,
            "off_target_ref": off_ref,
            "pocket_center": [11.4, 0.0, 0.0],
            "pocket_radius_a": 20.0,
        }
    )
    assert res.content_type.value == "text"
    assert res.metadata["alignment_method"] == "sequence_alignment"
    assert res.metadata["pocket_ca_rmsd_a"] < 0.01
    assert res.metadata["divergent_count"] == 1
    assert res.metadata["conserved_count"] == 7
    assert res.metadata["divergent_residues"][0]["on_residue"] == "A:TYR13"
    assert res.metadata["divergent_residues"][0]["off_residue"] == "A:PHE14"


@pytest.mark.asyncio
async def test_compare_paralog_pockets_captures_rim_residue_via_ligand_heavy_atom_contact():
    """Rim selectivity handles (CA > 12 A from center, sidechain < 6 A from ligand) must be captured."""
    storage = _FakeStorage()
    # Core residues near origin + rim ALA255 whose CA is at x=14.5 A, CB at x=11.0 A;
    # bound ligand spans x=0..8 A so min heavy-atom distance from ALA255 to ligand is 3.0 A.
    on_lines = [
        "ATOM      1  CA  VAL A 240       0.000   0.000   0.000  1.00 10.00           C",
        "ATOM      2  CA  LEU A 241       3.800   0.000   0.000  1.00 10.00           C",
        "ATOM      3  CA  TYR A 242       3.800   3.800   0.000  1.00 10.00           C",
        "ATOM      4  CA  GLY A 243       0.000   3.800   0.000  1.00 10.00           C",
        "ATOM      5  CA  ALA A 255      14.500   0.000   0.000  1.00 10.00           C",
        "ATOM      6  CB  ALA A 255      11.000   0.000   0.000  1.00 10.00           C",
        "HETATM    7  C1  LIG A 500       1.000   1.000   0.000  1.00 15.00           C",
        "HETATM    8  C2  LIG A 500       2.400   1.000   0.000  1.00 15.00           C",
        "HETATM    9  C3  LIG A 500       3.800   1.000   0.000  1.00 15.00           C",
        "HETATM   10  C4  LIG A 500       5.200   1.000   0.000  1.00 15.00           C",
        "HETATM   11  C5  LIG A 500       6.600   1.000   0.000  1.00 15.00           C",
        "HETATM   12  C6  LIG A 500       8.000   1.000   0.000  1.00 15.00           C",
        "END",
    ]
    off_lines = [
        "ATOM      1  CA  VAL A 240      10.000   0.000   0.000  1.00 10.00           C",
        "ATOM      2  CA  LEU A 241      13.800   0.000   0.000  1.00 10.00           C",
        "ATOM      3  CA  PHE A 242      13.800   3.800   0.000  1.00 10.00           C",
        "ATOM      4  CA  GLY A 243      10.000   3.800   0.000  1.00 10.00           C",
        "ATOM      5  CA  THR A 255      24.500   0.000   0.000  1.00 10.00           C",
        "END",
    ]
    on_ref = await storage.store("pdb", "\n".join(on_lines))
    off_ref = await storage.store("pdb", "\n".join(off_lines))

    tool = CompareParalogPocketsTool()
    tool.set_storage(storage)
    res = await tool.execute(
        {
            "on_target_ref": on_ref,
            "off_target_ref": off_ref,
            "pocket_center": [1.9, 1.9, 0.0],
            "pocket_radius_a": 8.0,
        }
    )
    assert res.content_type.value == "text"
    assert res.metadata["pocket_selection_mode"] == "ligand_heavy_atom_or_ca_radius"
    div_pairs = {(d["on_residue"], d["off_residue"]) for d in res.metadata["divergent_residues"]}
    assert ("A:TYR242", "A:PHE242") in div_pairs
    assert ("A:ALA255", "A:THR255") in div_pairs

