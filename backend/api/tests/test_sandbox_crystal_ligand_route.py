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

"""Tests for POST /api/sandbox/crystal-ligand, behind `aevom.ligand_from_pdb()`.

What is load-bearing: every reference is checked against the calling session
before anything is read, the molecule comes back as references the same session
can then load (not as an SDF in the response), and a refusal arrives as a status
the sandbox code can branch on. The rdkit service is stubbed; the chemistry is
tested in services/rdkit/tests/test_crystal_ligand.py.
"""

import pytest
from fastapi import HTTPException

from api.sandbox import routes
from api.sandbox.routes import CrystalLigandSandboxRequest
from api.sandbox.session import ReferenceNotAllowedError
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import DataStorageService

PDB = b"HETATM    1  C1  LIG A 501       1.000   2.000   3.000  1.00  0.00           C\nEND\n"
MOLBLOCK = "LIG A501\n     RDKit          3D\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n"


class FakeSandboxSession:
    client_session_id = "sess_1"


class FakeSessionManager:
    def __init__(self, error: Exception | None = None):
        self.allowed: list[str] = []
        self.checked: list[str] = []
        self.error = error

    async def validate_access(self, token, reference):
        self.checked.append(reference)
        if self.error is not None:
            raise self.error
        return FakeSandboxSession()

    async def add_allowed_ref(self, token, reference):
        self.allowed.append(reference)


def ok() -> dict:
    return {"success": True, "status": "ok", "sdf": MOLBLOCK, "smiles": "c1ccccc1", "formula": "C6H6",
            "formal_charge": 0, "inchikey": "UHOVQNZJYSORNB-UHFFFAOYSA-N",
            "residue": {"resname": "LIG", "chain": "A", "resnum": 501, "altloc": None},
            "atoms": [{"name": "C1", "element": "C"}], "warnings": [], "checks": []}


@pytest.fixture
def wired(monkeypatch):
    manager = FakeSessionManager()
    storage = DataStorageService(repository=InMemoryDataArtifactRepository())
    calls: list = []
    payload: dict = {"response": ok()}

    async def fake_call(self, endpoint, method="POST", json_data=None, timeout=30.0, retries=0):
        calls.append({"endpoint": endpoint, "json": json_data})
        outcome = payload["response"]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(routes, "get_session_manager", lambda: manager)
    monkeypatch.setattr(routes, "scoped_storage", lambda _s, session_id: SessionScopedStorage(storage, session_id))
    monkeypatch.setattr("api.tools.crystal_ligand.PrepareCrystalLigandTool._call_service", fake_call)
    return {"manager": manager, "storage": storage, "calls": calls, "payload": payload}


async def call(**kwargs):
    return await routes.sandbox_crystal_ligand(CrystalLigandSandboxRequest(**kwargs), x_sandbox_session="tok",
                                               session=None)


@pytest.mark.asyncio
class TestCrystalLigandRoute:
    async def test_the_molecule_comes_back_as_references_the_session_can_read(self, wired):
        structure = await wired["storage"].store("pdb", PDB, {"session_id": "sess_1"})

        response = await call(structure_ref=structure, resname="LIG")

        assert response.success and response.status == "ok"
        report = response.report
        assert "sdf" not in report
        assert report["sdf_ref"].startswith("sdf_") and report["smiles_ref"].startswith("smiles_")
        assert wired["manager"].allowed == [report["sdf_ref"], report["smiles_ref"]]
        assert (await wired["storage"].retrieve(report["sdf_ref"])).decode() == MOLBLOCK

    async def test_every_reference_is_checked_before_anything_is_read(self, wired):
        structure = await wired["storage"].store("pdb", PDB, {"session_id": "sess_1"})
        template = await wired["storage"].store("smiles", b"c1ccccc1", {"session_id": "sess_1"})

        await call(structure_ref=structure, resname="LIG", template_ref=template)

        assert wired["manager"].checked == [structure, template]
        assert wired["calls"][0]["json"]["template"] == "c1ccccc1"

    async def test_a_reference_outside_the_session_is_forbidden(self, wired):
        wired["manager"].error = ReferenceNotAllowedError("not yours")
        with pytest.raises(HTTPException) as refused:
            await call(structure_ref="pdb_abc12345", resname="LIG")
        assert refused.value.status_code == 403
        assert wired["calls"] == []

    async def test_a_refusal_is_a_status_not_an_http_error(self, wired):
        structure = await wired["storage"].store("pdb", PDB, {"session_id": "sess_1"})
        wired["payload"]["response"] = {"success": False, "status": "needs_template",
                                        "error": "LIG has no hydrogens.", "details": {"heavy_atoms": 29}}

        response = await call(structure_ref=structure, resname="LIG")

        assert not response.success and response.status == "needs_template"
        assert response.details == {"heavy_atoms": 29}
        assert wired["manager"].allowed == []

    async def test_a_missing_structure_is_not_found(self, wired):
        with pytest.raises(HTTPException) as missing:
            await call(structure_ref="pdb_00000000", resname="LIG")
        assert missing.value.status_code == 404
