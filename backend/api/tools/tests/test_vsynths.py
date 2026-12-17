# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Phase 5 Open V-SYNTHES SynthonScreenTool background workflow."""

from __future__ import annotations

from typing import Any

import pytest

from api.tools.vsynths import SynthonScreenTool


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
        return self._items[ref]


@pytest.mark.asyncio
async def test_synthon_screen_end_to_end_step_and_sync(monkeypatch):
    storage = _FakeStorage()
    rec_ref = await storage.store("pdb", "ATOM      1  CA  ALA A   1       0.0   0.0   0.0  1.00 20.00           C\nEND\n")
    monkeypatch.setenv("GNINA_SERVICE_URL", "http://gnina:8000")

    tool = SynthonScreenTool()
    tool.set_storage(storage)

    async def _fake_rdkit(path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if path == "/vsynths/prepare-mels":
            return {
                "success": True,
                "virtual_space_size": 64,
                "mels": [
                    {
                        "mel_id": "MEL_amide_A_01",
                        "reaction_id": "amide_coupling",
                        "role": "A",
                        "synthon_id": "OPEN_ACID_01",
                        "synthon_smiles": "O=C(O)c1ccccc1",
                        "mel_smiles": "CNC(=O)c1ccccc1",
                        "anchor_atom_idx": 1,
                        "cap_atom_idx": 0,
                    }
                ],
            }
        if path == "/vsynths/triage-poses":
            assert len(payload["poses"]) == 1
            return {
                "success": True,
                "num_passed": 1,
                "selected_mels": [
                    {
                        "mel_id": "MEL_amide_A_01",
                        "reaction_id": "amide_coupling",
                        "role": "A",
                        "synthon_id": "OPEN_ACID_01",
                        "synthon_smiles": "O=C(O)c1ccccc1",
                        "free_depth_a": 7.5,
                        "burial": 0.62,
                        "triage_score": 10.2,
                    }
                ],
            }
        if path == "/vsynths/enumerate":
            assert payload["forbidden_smarts"] == ["[F]"]
            return {
                "success": True,
                "num_enumerated": 4,
                "num_passed_gates": 2,
                "products": [
                    {
                        "id": "VS_amide_01_02",
                        "smiles": "O=C(Nc1ccncc1)c1ccccc1",
                        "reaction_id": "amide_coupling",
                        "synthon_a": "OPEN_ACID_01",
                        "synthon_b": "OPEN_AMINE_02",
                        "mw": 198.2,
                        "logp": 1.8,
                        "qed": 0.84,
                    }
                ],
            }
        raise AssertionError(f"Unexpected rdkit path: {path}")

    async def _fake_dock(receptor_pdb, ligands, box, exhaustiveness):
        return [
            {
                "id": lig["id"],
                "smiles": lig["smiles"],
                "affinity_kcal_mol": -8.4,
                "pose_sdf": f"{lig['id']}\n  RDKit\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n",
            }
            for lig in ligands
        ]

    async def _fake_gnina(receptor_pdb, sdf_blocks):
        return [
            {
                "compound_id": "VS_amide_01_02",
                "cnn_score": 0.88,
                "cnn_affinity": 7.6,
                "cnn_vs": 6.69,
                "sdf": sdf_blocks[0],
            }
        ]

    tool._post_rdkit = _fake_rdkit  # type: ignore[method-assign]
    tool._dock_batch = _fake_dock  # type: ignore[method-assign]
    tool._rescore_gnina = _fake_gnina  # type: ignore[method-assign]

    args = {
        "receptor_ref": rec_ref,
        "center_x": 0.0, "center_y": 0.0, "center_z": 0.0,
        "forbidden_smarts": ["[F]"],
    }

    # Test step-based BackgroundTool submission + step
    submitted = await tool.submit(args)
    assert submitted.upstream_id.startswith("vsynths_")
    step = await tool.step({"result": submitted.result}, storage)
    assert step.done is True
    assert step.checkpoint["gnina_rescored"] is True
    assert step.checkpoint["hits"][0]["cnn_vs"] == 6.69
    assert step.checkpoint["poses_sdf_ref"].startswith("sdf_")

    # Test sync fallback execute()
    res = await tool.execute(args)
    assert res.content_type.value == "text"
    assert "VS_amide_01_02" in res.data
    assert "CNN_VS=6.69" in res.data
