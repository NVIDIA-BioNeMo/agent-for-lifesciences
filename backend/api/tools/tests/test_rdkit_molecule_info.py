# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for RDKitMoleculeInfoTool accepting both smiles_* and sdf_* references."""

from unittest.mock import AsyncMock

import pytest

from api.storage import (
    DataStorageService,
    InMemoryDataArtifactRepository,
    SessionScopedStorage,
)
from api.tools.base import _storage_ctx
from api.tools.rdkit import RDKitMoleculeInfoTool


SAMPLE_V2000_ETHANOL = """ethanol
     RDKit          3D

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.1000    1.2000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  2  3  1  0
M  END
$$$$
"""


@pytest.mark.asyncio
async def test_molecule_info_sends_sdf_payload_for_sdf_ref(monkeypatch):
    repo = InMemoryDataArtifactRepository()
    storage = SessionScopedStorage(DataStorageService(repository=repo), "sess_mol_sdf")
    sdf_ref = await storage.store("sdf", SAMPLE_V2000_ETHANOL.encode("utf-8"), description="Ethanol")

    tool = RDKitMoleculeInfoTool()
    captured = {}

    async def fake_call_service(endpoint, method="POST", json_data=None, timeout=30.0):
        captured["endpoint"] = endpoint
        captured["json_data"] = json_data
        return {
            "success": True,
            "info": {
                "smiles": "CCO",
                "canonical_smiles": "CCO",
                "molecular_formula": "C2H6O",
                "molecular_weight": 46.07,
                "num_atoms": 3,
                "num_bonds": 2,
                "num_rings": 0,
                "num_rotatable_bonds": 0,
                "num_hbd": 1,
                "num_hba": 1,
                "logp": -0.0,
                "tpsa": 20.23,
            },
        }

    monkeypatch.setattr(tool, "_call_service", fake_call_service)
    token = _storage_ctx.set(storage)
    try:
        result = await tool.execute({"smiles_ref": sdf_ref})
    finally:
        _storage_ctx.reset(token)

    assert result.content_type.value == "text"
    assert captured["endpoint"] == "/molecule-info"
    assert "sdf" in captured["json_data"]
    assert "smiles" not in captured["json_data"]
    assert "CCO" in result.to_tool_response()
    assert "C2H6O" in result.to_tool_response()


@pytest.mark.asyncio
async def test_molecule_info_sends_smiles_payload_for_smiles_ref(monkeypatch):
    repo = InMemoryDataArtifactRepository()
    storage = SessionScopedStorage(DataStorageService(repository=repo), "sess_mol_smi")
    smi_ref = await storage.store("smiles", b"CCO", description="Ethanol")

    tool = RDKitMoleculeInfoTool()
    call_spy = AsyncMock(
        return_value={
            "success": True,
            "info": {
                "smiles": "CCO",
                "canonical_smiles": "CCO",
                "molecular_formula": "C2H6O",
                "molecular_weight": 46.07,
            },
        }
    )
    monkeypatch.setattr(tool, "_call_service", call_spy)
    token = _storage_ctx.set(storage)
    try:
        result = await tool.execute({"smiles_ref": smi_ref})
    finally:
        _storage_ctx.reset(token)

    assert result.content_type.value == "text"
    assert call_spy.await_args.kwargs["json_data"] == {"smiles": "CCO"}
