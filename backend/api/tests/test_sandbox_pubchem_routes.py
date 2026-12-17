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

"""Tests for backend-proxied PubChem and RCSB CCD sandbox routes.

Covers:
- POST /api/sandbox/pubchem/search
- POST /api/sandbox/pubchem/properties
- POST /api/sandbox/pubchem/sdf
- POST /api/sandbox/rcsb/ccd
"""

from types import SimpleNamespace
from typing import Any

import httpx
import pubchempy as pcp
import pytest
from fastapi import HTTPException

from api.sandbox import routes
from api.sandbox.routes import (
    PubChemPropertiesSandboxRequest,
    PubChemSdfSandboxRequest,
    PubChemSearchSandboxRequest,
    RcsbCcdSandboxRequest,
)
from api.sandbox.session import SandboxSession, SessionNotFoundError
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.service import DataStorageService

SAMPLE_SDF_3D = "2244\n  -OEChem-3D\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n"
SAMPLE_SDF_2D = "2244\n  -OEChem-2D\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n"


class FakeSessionManager:
    def __init__(self, max_accesses: int | None = None, missing: bool = False):
        self.missing = missing
        self.saved = 0
        self.allowed_added: list[str] = []
        self.session = SandboxSession(
            id="tok_test_12345678",
            allowed_refs=set(),
            max_accesses=max_accesses,
            client_session_id="chat_sess_1",
        )

    async def get_session(self, token: str) -> SandboxSession:
        if self.missing:
            raise SessionNotFoundError(f"Session not found: {token}")
        return self.session

    async def _save_session(self, session: SandboxSession) -> None:
        self.saved += 1

    async def add_allowed_ref(self, token: str, reference: str) -> None:
        self.session.allowed_refs.add(reference)
        self.allowed_added.append(reference)


@pytest.fixture
def sandbox_env(monkeypatch):
    manager = FakeSessionManager()
    storage = DataStorageService(repository=InMemoryDataArtifactRepository())
    monkeypatch.setattr(routes, "get_session_manager", lambda: manager)
    monkeypatch.setattr(
        routes,
        "scoped_storage",
        lambda _db, session_id: SessionScopedStorage(storage, session_id),
    )
    return {"manager": manager, "storage": storage}


@pytest.mark.asyncio
class TestSessionAuthAndRateLimiting:
    async def test_invalid_session_returns_401(self, monkeypatch):
        monkeypatch.setattr(
            routes, "get_session_manager", lambda: FakeSessionManager(missing=True)
        )
        with pytest.raises(HTTPException) as excinfo:
            await routes.sandbox_pubchem_search(
                PubChemSearchSandboxRequest(name="aspirin"),
                x_sandbox_session="bad_token",
            )
        assert excinfo.value.status_code == 401

    async def test_rate_limit_exceeded_returns_429(self, monkeypatch):
        manager = FakeSessionManager(max_accesses=1)
        monkeypatch.setattr(routes, "get_session_manager", lambda: manager)
        monkeypatch.setattr(routes.pcp, "get_compounds", lambda name, ns: [])

        first = await routes.sandbox_pubchem_search(
            PubChemSearchSandboxRequest(name="aspirin"),
            x_sandbox_session="tok_test_12345678",
        )
        assert first.found is False
        assert manager.session.access_count == 1

        with pytest.raises(HTTPException) as excinfo:
            await routes.sandbox_pubchem_search(
                PubChemSearchSandboxRequest(name="caffeine"),
                x_sandbox_session="tok_test_12345678",
            )
        assert excinfo.value.status_code == 429


@pytest.mark.asyncio
class TestPubChemSearchAndProperties:
    async def test_pubchem_search_returns_compound_identifiers(
        self, sandbox_env, monkeypatch
    ):
        fake_compound = SimpleNamespace(
            cid=2244,
            iupac_name="2-acetyloxybenzoic acid",
            smiles=None,
            isomeric_smiles="CC(=O)Oc1ccccc1C(=O)O",
            inchi="InChI=1S/C9H8O4/...",
            inchikey="BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
        )
        monkeypatch.setattr(
            routes.pcp, "get_compounds", lambda name, ns: [fake_compound]
        )

        resp = await routes.sandbox_pubchem_search(
            PubChemSearchSandboxRequest(name="aspirin"),
            x_sandbox_session="tok_test_12345678",
        )
        assert resp.found is True
        assert resp.error is None
        assert resp.compound == {
            "cid": 2244,
            "name": "2-acetyloxybenzoic acid",
            "isomeric_smiles": "CC(=O)Oc1ccccc1C(=O)O",
            "inchi": "InChI=1S/C9H8O4/...",
            "inchi_key": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
        }

    async def test_pubchem_search_missing_compound_returns_found_false(
        self, sandbox_env, monkeypatch
    ):
        monkeypatch.setattr(routes.pcp, "get_compounds", lambda name, ns: [])

        resp = await routes.sandbox_pubchem_search(
            PubChemSearchSandboxRequest(name="nonexistent_compound_xyz"),
            x_sandbox_session="tok_test_12345678",
        )
        assert resp.found is False
        assert resp.compound is None
        assert resp.error is None

    async def test_pubchem_properties_returns_descriptors_and_handles_not_found(
        self, sandbox_env, monkeypatch
    ):
        fake_props = SimpleNamespace(
            cid=2244,
            molecular_weight=180.16,
            molecular_formula="C9H8O4",
            xlogp=1.2,
            tpsa=63.6,
            charge=0,
            exact_mass=180.042258,
            complexity=212.0,
            h_bond_donor_count=1,
            h_bond_acceptor_count=4,
            rotatable_bond_count=3,
            heavy_atom_count=13,
        )
        monkeypatch.setattr(
            routes.pcp.Compound, "from_cid", lambda cid: fake_props
        )

        resp = await routes.sandbox_pubchem_properties(
            PubChemPropertiesSandboxRequest(cid=2244),
            x_sandbox_session="tok_test_12345678",
        )
        assert resp.found is True
        assert resp.properties["molecular_weight"] == 180.16
        assert resp.properties["h_bond_acceptor_count"] == 4

        def _raise_not_found(cid: int):
            raise pcp.NotFoundError()

        monkeypatch.setattr(routes.pcp.Compound, "from_cid", _raise_not_found)
        missing = await routes.sandbox_pubchem_properties(
            PubChemPropertiesSandboxRequest(cid=999999999),
            x_sandbox_session="tok_test_12345678",
        )
        assert missing.found is False
        assert missing.properties is None


@pytest.mark.asyncio
class TestPubChemSdfAndRcsbCcd:
    async def test_pubchem_sdf_falls_back_from_3d_404_to_2d_and_grants_ref(
        self, sandbox_env, monkeypatch
    ):
        urls_called: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            urls_called.append(str(request.url))
            if "record_type=3d" in str(request.url):
                return httpx.Response(404, text="PUGREST.NotFound")
            return httpx.Response(200, text=SAMPLE_SDF_2D)

        transport = httpx.MockTransport(handler)
        real_async_client = httpx.AsyncClient
        monkeypatch.setattr(
            routes.httpx,
            "AsyncClient",
            lambda **kw: real_async_client(transport=transport, **kw),
        )

        resp = await routes.sandbox_pubchem_sdf(
            PubChemSdfSandboxRequest(cid=2244, name="aspirin"),
            x_sandbox_session="tok_test_12345678",
            session=None,
        )
        assert resp.success is True
        assert resp.reference and resp.reference.startswith("sdf_")
        assert len(urls_called) == 2
        assert "record_type=3d" in urls_called[0]
        assert sandbox_env["manager"].allowed_added == [resp.reference]

        stored_bytes, meta = await sandbox_env["storage"].retrieve_with_metadata(
            resp.reference
        )
        assert stored_bytes.decode("utf-8") == SAMPLE_SDF_2D
        assert meta["pubchem_cid"] == 2244
        assert meta["name"] == "aspirin"
        assert meta["session_id"] == "chat_sess_1"

    async def test_rcsb_ccd_resolves_identifier_and_handles_204(
        self, sandbox_env, monkeypatch
    ):
        fake_compound = SimpleNamespace(inchikey="KTUFNOKKBVMGRW-UHFFFAOYSA-N")
        monkeypatch.setattr(
            routes.pcp, "get_compounds", lambda name, ns: [fake_compound]
        )

        status_state: dict[str, Any] = {
            "status": 200,
            "json": {"result_set": [{"identifier": "STI"}]},
        }

        def rcsb_handler(request: httpx.Request) -> httpx.Response:
            if status_state["status"] == 204:
                return httpx.Response(204)
            return httpx.Response(status_state["status"], json=status_state["json"])

        transport = httpx.MockTransport(rcsb_handler)
        real_async_client = httpx.AsyncClient
        monkeypatch.setattr(
            routes.httpx,
            "AsyncClient",
            lambda **kw: real_async_client(transport=transport, **kw),
        )

        hit = await routes.sandbox_rcsb_ccd(
            RcsbCcdSandboxRequest(molecule_name="imatinib"),
            x_sandbox_session="tok_test_12345678",
        )
        assert hit.found is True
        assert hit.ccd_code == "STI"

        status_state["status"] = 204
        miss = await routes.sandbox_rcsb_ccd(
            RcsbCcdSandboxRequest(molecule_name="novel_analog"),
            x_sandbox_session="tok_test_12345678",
        )
        assert miss.found is False
        assert miss.ccd_code is None
