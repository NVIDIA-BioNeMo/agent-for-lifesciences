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

"""Tests for the prepare_crystal_ligand tool.

The rdkit service is stubbed; the chemistry is tested in
services/rdkit/tests/test_crystal_ligand.py. What matters here: the molecule
comes back as stored references md_equilibrate takes, the answer names the next
call and what the user should hear first (removed heterogens, alternate
conformations), and every refusal says what to ask the user for instead of
leaving the model to improvise a SMILES.
"""

import pytest

from api.storage import DataStorageService, InMemoryDataArtifactRepository
from api.tools.base import ContentType
from api.tools.crystal_ligand import PrepareCrystalLigandTool

PDB = b"HETATM    1  C1  LIG A 501       1.000   2.000   3.000  1.00  0.00           C\nEND\n"
MOLBLOCK = "LIG A501\n     RDKit          3D\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n"


def ok(**overrides) -> dict:
    payload = {
        "success": True,
        "status": "ok",
        "sdf": MOLBLOCK,
        "smiles": "CNC(=O)C[C@H](Nc1ncnc2ccccc12)c1ccc(C#N)cc1",
        "inchikey": "AAAAAAAAAAAAAA-UHFFFAOYSA-N",
        "formula": "C19H17N5O",
        "formal_charge": 0,
        "charged_atoms": [],
        "heavy_atoms": 25,
        "num_atoms": 42,
        "stereocentres": {"C9": "S"},
        "source": "rdDetermineBonds on the structure's own hydrogens",
        "residue": {"resname": "LIG", "chain": "A", "resnum": 501, "altloc": "A"},
        "altlocs": [{"id": "A", "occupancy": 0.6, "used": True},
                    {"id": "B", "occupancy": 0.4, "used": False, "same_molecule": True, "max_shift_A": 4.95}],
        "checks": [{"check": "aromatic rings are flat", "passed": True, "details": []}],
        "warnings": ["net charge assumed +0; pass expected_charge if the compound carries another",
                     "2 alternate conformations; using A (occupancy 0.6); the others: B (occupancy 0.4)"],
        "other_heterogens": {"3PG": 1},
        "atoms": [{"name": "C1", "element": "C"}],
    }
    payload.update(overrides)
    return payload


def refused(status: str, error: str, details: dict | None = None) -> dict:
    return {"success": False, "status": status, "error": error, "details": details or {}}


@pytest.fixture
def storage():
    return DataStorageService(repository=InMemoryDataArtifactRepository())


@pytest.fixture
def tool(storage):
    instance = PrepareCrystalLigandTool()
    instance._storage = storage
    return instance


def stub(tool, payload, calls: list | None = None):
    async def _call(endpoint, method="POST", json_data=None, timeout=30.0, retries=0):
        if calls is not None:
            calls.append({"endpoint": endpoint, "json": json_data})
        if isinstance(payload, Exception):
            raise payload
        return payload

    tool._call_service = _call


@pytest.mark.asyncio
class TestRequest:
    async def test_needs_a_structure_and_a_residue(self, tool):
        result = await tool.execute({"structure_ref": "pdb_abc12345"})
        assert result.content_type is ContentType.ERROR
        assert "resname" in result.data

    async def test_refuses_a_long_residue_name(self, tool, storage):
        ref = await storage.store("pdb", PDB)
        result = await tool.execute({"structure_ref": ref, "resname": "LIGAND"})
        assert result.content_type is ContentType.ERROR

    async def test_sends_the_structure_text_and_only_what_was_given(self, tool, storage):
        ref = await storage.store("pdb", PDB)
        calls: list = []
        stub(tool, ok(), calls)

        await tool.execute({"structure_ref": ref, "resname": "lig"})

        sent = calls[0]
        assert sent["endpoint"] == "/crystal-ligand"
        assert sent["json"] == {"structure_pdb": PDB.decode(), "resname": "LIG"}

    async def test_a_template_reference_is_resolved_to_its_content(self, tool, storage):
        ref = await storage.store("pdb", PDB)
        template = await storage.store("smiles", b"c1ccccc1")
        calls: list = []
        stub(tool, ok(), calls)

        await tool.execute({"structure_ref": ref, "resname": "LIG", "chain": "A", "resnum": 501,
                            "altloc": "B", "template_ref": template, "expected_charge": -1})

        sent = calls[0]["json"]
        assert sent["template"] == "c1ccccc1" and sent["template_source"] == template
        assert (sent["chain"], sent["resnum"], sent["altloc"], sent["expected_charge"]) == ("A", 501, "B", -1)

    async def test_an_unknown_structure_is_an_error_not_a_call(self, tool):
        calls: list = []
        stub(tool, ok(), calls)
        result = await tool.execute({"structure_ref": "pdb_00000000", "resname": "LIG"})

        assert result.content_type is ContentType.ERROR
        assert calls == []

    async def test_a_service_failure_is_reported(self, tool, storage):
        ref = await storage.store("pdb", PDB)
        stub(tool, ConnectionError("rdkit is down"))
        result = await tool.execute({"structure_ref": ref, "resname": "LIG"})

        assert result.content_type is ContentType.ERROR
        assert "rdkit is down" in result.data


@pytest.mark.asyncio
class TestSuccess:
    async def test_the_molecule_is_stored_as_sdf_and_smiles_references(self, tool, storage):
        ref = await storage.store("pdb", PDB)
        stub(tool, ok())
        result = await tool.execute({"structure_ref": ref, "resname": "LIG"})

        sdf_ref, smiles_ref = result.metadata["sdf_ref"], result.metadata["smiles_ref"]
        assert sdf_ref.startswith("sdf_") and smiles_ref.startswith("smiles_")
        assert (await storage.retrieve(sdf_ref)).decode() == MOLBLOCK
        _, metadata = await storage.retrieve_with_metadata(sdf_ref)
        assert metadata["source"] == "prepare_crystal_ligand"
        assert metadata["from_structure"] == ref

    async def test_the_answer_names_the_md_call(self, tool, storage):
        ref = await storage.store("pdb", PDB)
        stub(tool, ok())
        result = await tool.execute({"structure_ref": ref, "resname": "LIG"})

        assert f"ligand_refs=['{result.metadata['sdf_ref']}']" in result.data
        assert f"structure_ref='{ref}'" in result.data

    async def test_the_smiles_is_not_put_in_front_of_the_model(self, tool, storage):
        # A SMILES in the transcript is one the model will retype; it gets the reference.
        ref = await storage.store("pdb", PDB)
        stub(tool, ok())
        result = await tool.execute({"structure_ref": ref, "resname": "LIG"})
        assert ok()["smiles"] not in result.data

    async def test_removed_heterogens_and_alternate_conformations_are_said(self, tool, storage):
        ref = await storage.store("pdb", PDB)
        stub(tool, ok())
        result = await tool.execute({"structure_ref": ref, "resname": "LIG"})

        assert "3PG x1" in result.data
        assert "alternate conformations" in result.data
        assert "net charge assumed" in result.data
        assert "C9 S" in result.data

    async def test_a_failed_check_is_said(self, tool, storage):
        ref = await storage.store("pdb", PDB)
        stub(tool, ok(checks=[{"check": "aromatic rings are flat", "passed": False, "details": ["ring"]}]))
        result = await tool.execute({"structure_ref": ref, "resname": "LIG"})
        assert "Failed checks: aromatic rings are flat" in result.data


@pytest.mark.asyncio
class TestRefusals:
    async def test_a_bare_residue_asks_for_the_compound_not_for_a_guess(self, tool, storage):
        ref = await storage.store("pdb", PDB)
        stub(tool, refused("needs_template", "LIG has no hydrogens and no bond orders."))
        result = await tool.execute({"structure_ref": ref, "resname": "LIG"})

        assert result.content_type is ContentType.ERROR
        assert "needs_template" in result.data
        assert "Ask the user" in result.data
        assert "MolFromPDBBlock" in result.data

    async def test_a_template_mismatch_lists_the_atoms(self, tool, storage):
        ref = await storage.store("pdb", PDB)
        mismatches = [{"atom": f"C{i:02d}", "template_H": 2, "structure_H": 1} for i in range(1, 9)]
        stub(tool, refused("template_mismatch", "The template disagrees.", {"mismatches": mismatches}))
        result = await tool.execute({"structure_ref": ref, "resname": "LIG"})

        assert "C01 (structure 1 H, template 2 H)" in result.data
        assert "and 2 more" in result.data

    async def test_a_missing_charge_is_asked_for(self, tool, storage):
        ref = await storage.store("pdb", PDB)
        stub(tool, refused("charge_needed", "rdDetermineBonds could not build it at +0."))
        result = await tool.execute({"structure_ref": ref, "resname": "LIG"})

        assert "net charge" in result.data and "expected_charge" in result.data
