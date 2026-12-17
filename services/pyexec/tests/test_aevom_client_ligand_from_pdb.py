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

"""Tests for `aevom.ligand_from_pdb()` in the sandbox client.

The helper replaces the call that went wrong -- `Chem.MolFromPDBBlock(...,
sanitize=True)` on a ligand without bond orders -- with the backend's
preparation. Pinned here: the request it sends (references, not structures), the
report it returns and the references it makes readable, and that a refusal is an
exception carrying its status, so sandbox code can branch on what to ask for.

The backend is stubbed; the route is tested in
backend/api/tests/test_sandbox_crystal_ligand_route.py, the chemistry in
services/rdkit/tests/test_crystal_ligand.py.
"""

import json

import pytest

from app.aevom_client import AevomClient, AevomError, LigandNotPreparedError

STRUCTURE = "pdb_abc12345"


class FakeHTTPResponse:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def client(monkeypatch):
    requests: list[dict] = []
    state = {"response": {"success": True, "status": "ok", "report": {
        "sdf_ref": "sdf_lig00001", "smiles_ref": "smiles_lig0001", "formula": "C27H26N6O4", "formal_charge": 0,
        "stereocentres": {"C17": "S"}, "atoms": [{"name": "N33", "aromatic": True, "hydrogens": 0}]}}}
    instance = AevomClient(session_token="tok", backend_url="http://backend:8000", allowed_refs={STRUCTURE})

    def fake_urlopen(request, timeout=None):
        requests.append({"url": request.full_url, "headers": dict(request.headers),
                         "json": json.loads(request.data.decode("utf-8"))})
        return FakeHTTPResponse(json.dumps(state["response"]).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    instance.requests = requests
    instance.state = state
    return instance


class TestLigandFromPdb:
    def test_posts_references_to_the_sandbox_route(self, client):
        client.ligand_from_pdb(STRUCTURE, "LIG")

        sent = client.requests[0]
        assert sent["url"].endswith("/api/sandbox/crystal-ligand")
        assert sent["headers"]["X-sandbox-session"] == "tok"
        assert sent["json"] == {"structure_ref": STRUCTURE, "resname": "LIG"}

    def test_passes_the_optional_fields_only_when_given(self, client):
        client.ligand_from_pdb(STRUCTURE, "LIG", chain="A", resnum=501, altloc="B", template_ref="sdf_tmpl0001",
                               expected_charge=-1)

        assert client.requests[0]["json"] == {
            "structure_ref": STRUCTURE, "resname": "LIG", "chain": "A", "resnum": 501, "altloc": "B",
            "template_ref": "sdf_tmpl0001", "expected_charge": -1}

    def test_returns_the_report_and_makes_its_references_readable(self, client):
        report = client.ligand_from_pdb(STRUCTURE, "LIG")

        assert report["formula"] == "C27H26N6O4"
        assert report["atoms"][0]["name"] == "N33"
        assert {"sdf_lig00001", "smiles_lig0001"} <= client._allowed_refs

    def test_a_refusal_raises_with_its_status(self, client):
        client.state["response"] = {"success": False, "status": "needs_template",
                                    "error": "LIG has no hydrogens.", "details": {"heavy_atoms": 29}}

        with pytest.raises(LigandNotPreparedError) as refused:
            client.ligand_from_pdb(STRUCTURE, "LIG")

        assert refused.value.status == "needs_template"
        assert refused.value.details == {"heavy_atoms": 29}
        assert "no hydrogens" in str(refused.value)
        assert isinstance(refused.value, AevomError)

    def test_the_refusal_type_is_reachable_from_the_client(self, client):
        # Sandbox code sees only the `aevom` instance, so this is how it names the exception.
        assert client.LigandNotPreparedError is LigandNotPreparedError
