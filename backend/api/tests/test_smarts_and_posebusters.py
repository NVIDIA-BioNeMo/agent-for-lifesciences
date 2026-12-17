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

"""Tests for forbidden_smarts/required_smarts exclusions and PoseBusters hooks."""

from __future__ import annotations

import pytest

from api.conversations import candidates, exclusions
from api.tools.base import ContentType
from api.tools.molecule_gates import MoleculeGatesTool
from api.tools.pose_validation import format_pose_validation_note


class TestSmartsExclusionsPropagation:
    def test_forbidden_and_required_smarts_preserved_in_candidate_gate_rows(self):
        verdict = {
            "smiles": "c1ccc2ncncc2c1",
            "properties": {"mw": 130.15},
            "alerts": {"pains": [], "brenk": []},
            "gates": [
                {
                    "name": "forbidden_smarts",
                    "value": 1,
                    "bound": "= 0",
                    "passed": False,
                    "hits": ["quinazoline"],
                },
                {
                    "name": "required_smarts",
                    "value": 0,
                    "bound": "= 1",
                    "passed": False,
                    "missing": ["sulfonamide"],
                },
            ],
            "passed": False,
            "failures": ["forbidden substructures 1 violates = 0 [quinazoline]"],
        }
        rows = candidates._gate_rows(verdict)
        by_name = {r["name"]: r for r in rows}
        assert by_name["forbidden_smarts"]["hits"] == ["quinazoline"]
        assert by_name["required_smarts"]["missing"] == ["sulfonamide"]

        derived = exclusions.derive(
            [
                {
                    "smiles": "c1ccc2ncncc2c1",
                    "passed": False,
                    "gates": rows,
                }
            ]
        )
        kinds = {(r.kind, r.feature) for r in derived}
        assert ("alert", "quinazoline") in kinds
        assert ("required", "sulfonamide") in kinds

        descriptions = {r.feature: r.describe() for r in derived}
        assert "Avoid the quinazoline substructure" in descriptions["quinazoline"]
        assert "Include the sulfonamide substructure" in descriptions["sulfonamide"]

    @pytest.mark.asyncio
    async def test_molecule_gates_rejects_malformed_smarts_arguments(self):
        tool = MoleculeGatesTool()
        res = await tool.execute(
            {"smiles": ["CCO"], "forbidden_smarts": [{"name": "bad"}]}
        )
        assert res.content_type == ContentType.ERROR
        assert res.metadata.get("invalid_arguments") is True

        res2 = await tool.execute(
            {"smiles": ["CCO"], "required_smarts": "not-a-list"}
        )
        assert res2.content_type == ContentType.ERROR
        assert res2.metadata.get("invalid_arguments") is True

    @pytest.mark.asyncio
    async def test_repeat_offences_flags_repeated_forbidden_smarts(self, monkeypatch):
        async def fake_load():
            return [
                {
                    "smiles": "c1ccc2ncncc2c1",
                    "passed": False,
                    "gates": [
                        {
                            "name": "forbidden_smarts",
                            "passed": False,
                            "hits": ["quinazoline"],
                        }
                    ],
                }
            ]

        import api.tools.candidates as cand_tools

        monkeypatch.setattr(cand_tools, "load_candidates", fake_load)
        lines = await MoleculeGatesTool()._repeat_offences(
            [
                {
                    "passed": False,
                    "alerts": {},
                    "gates": [
                        {
                            "name": "forbidden_smarts",
                            "passed": False,
                            "hits": ["quinazoline"],
                        }
                    ],
                }
            ]
        )
        assert any("quinazoline" in line for line in lines)


class TestPoseValidationFormatting:
    def test_single_pose_pass_and_clash_warning(self):
        ok_note = format_pose_validation_note(
            {
                "total": 1,
                "passed": 1,
                "failed": 0,
                "results": [
                    {
                        "name": "UNL",
                        "passes_all": True,
                        "failed_checks": [],
                        "min_protein_ligand_distance_a": 3.12,
                        "worst_clash": None,
                    }
                ],
            },
            batch=False,
        )
        assert "PASSED" in ok_note
        assert "3.12 A" in ok_note

        clash_note = format_pose_validation_note(
            {
                "total": 1,
                "passed": 0,
                "failed": 1,
                "results": [
                    {
                        "name": "UNL",
                        "passes_all": False,
                        "failed_checks": ["minimum_distance_to_protein"],
                        "min_protein_ligand_distance_a": 2.10,
                        "worst_clash": {
                            "receptor_residue": "A:THR376",
                            "receptor_atom": "OG1",
                            "ligand_element": "O",
                            "distance_a": 2.10,
                        },
                    }
                ],
            },
            batch=False,
        )
        assert "WARNING" in clash_note
        assert "FAILED" in clash_note
        assert "minimum_distance_to_protein" in clash_note
        assert "A:THR376:OG1" in clash_note
        assert "2.10 A" in clash_note

    def test_batch_warning_lists_failed_compounds(self):
        note = format_pose_validation_note(
            {
                "total": 2,
                "passed": 1,
                "failed": 1,
                "results": [
                    {"name": "good_cmp", "passes_all": True, "failed_checks": []},
                    {
                        "name": "bad_cmp",
                        "passes_all": False,
                        "failed_checks": ["minimum_distance_to_protein"],
                        "min_protein_ligand_distance_a": 2.05,
                        "worst_clash": {
                            "receptor_residue": "A:THR376",
                            "receptor_atom": "OG1",
                            "ligand_element": "O",
                            "distance_a": 2.05,
                        },
                    },
                ],
            },
            batch=True,
        )
        assert "1/2" in note
        assert "bad_cmp" in note
        assert "A:THR376:OG1" in note


class TestPoseValidateToolAndTypeSafety:
    @pytest.mark.asyncio
    async def test_validate_docked_poses_rejects_bytes_instead_of_swallowing(self):
        from api.tools.pose_validation import validate_docked_poses

        with pytest.raises(TypeError, match="str, got bytes"):
            await validate_docked_poses(
                b"ATOM      1  CA  ALA A   1       0.000   0.000   0.000\nEND\n",  # type: ignore[arg-type]
                [{"name": "LIG", "sdf": "dummy\nM  END\n$$$$"}],
            )

    @pytest.mark.asyncio
    async def test_pose_validate_tool_runs_and_is_gated_outside_core(self, monkeypatch):
        from api.storage.memory import InMemoryDataArtifactRepository
        from api.storage.scoped import SessionScopedStorage
        from api.storage.service import DataStorageService
        from api.tools.base import _session_id_ctx, _storage_ctx
        from api.tools.packs import CORE_TOOL_NAMES, GATED_PACK_TOOL_NAMES
        from api.tools.pose_validation import PoseValidateTool

        assert "pose_validate" not in CORE_TOOL_NAMES
        assert "pose_validate" in GATED_PACK_TOOL_NAMES

        storage = SessionScopedStorage(
            DataStorageService(repository=InMemoryDataArtifactRepository()), "sess_pv"
        )
        t1, t2 = _storage_ctx.set(storage), _session_id_ctx.set("sess_pv")
        try:
            rec_ref = await storage.store(
                data_type="pdb",
                content=b"ATOM      1  CA  ALA A   1       0.000   0.000   0.000\nEND\n",
            )
            sdf_ref = await storage.store(
                data_type="sdf",
                content=(
                    b"pose_1\n  RDKit 3D\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n"
                    b"    3.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
                    b"M  END\n$$$$\n"
                ),
            )

            captured: dict = {}

            async def _fake_validate(rec_text, ligands, **kwargs):
                captured["is_str"] = isinstance(rec_text, str)
                captured["count"] = len(ligands)
                return {
                    "success": True,
                    "total": len(ligands),
                    "passed": len(ligands),
                    "failed": 0,
                    "results": [
                        {
                            "name": ligands[0]["name"],
                            "passes_all": True,
                            "failed_checks": [],
                            "min_protein_ligand_distance_a": 3.5,
                            "worst_clash": None,
                        }
                    ],
                }

            monkeypatch.setattr(
                "api.tools.pose_validation.validate_docked_poses", _fake_validate
            )

            tool = PoseValidateTool()
            res = await tool.execute(
                {"receptor_pdb_ref": rec_ref, "poses_sdf_ref": sdf_ref}
            )
            assert res.content_type == ContentType.DATA_REFERENCE, res.data
            assert captured == {"is_str": True, "count": 1}
            assert "PASSED" in res.metadata["message"]
            assert str(res.data).startswith("json_")
        finally:
            _storage_ctx.reset(t1)
            _session_id_ctx.reset(t2)

    @pytest.mark.asyncio
    async def test_validate_docked_poses_logs_diagnostic_read_timeout(self, monkeypatch, caplog):
        import logging
        import httpx
        from api.tools.pose_validation import validate_docked_poses

        class FakeAsyncClient:
            def __init__(self, *args, **kwargs):
                self.timeout = kwargs.get("timeout")

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def post(self, url, json=None):
                assert json["include_energy_ratio"] is False
                assert json["timeout_s"] == 35.0
                raise httpx.ReadTimeout("")

        monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
        with caplog.at_level(logging.WARNING, logger="api.tools.pose_validation"):
            res = await validate_docked_poses(
                "ATOM      1  CA  ALA A   1       0.000   0.000   0.000\nEND\n",
                [{"name": "LIG", "sdf": "LIG\n  RDKit\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n"}],
                timeout=45.0,
                include_energy_ratio=False,
            )
        assert res is None
        assert any("ReadTimeout" in rec.message and "45s" in rec.message for rec in caplog.records)

