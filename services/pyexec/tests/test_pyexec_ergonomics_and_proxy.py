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

"""Tests for PyExec chemistry ergonomics, trajectory warnings, and zero-egress proxy calls."""

import io
import json

import pytest

import app.aevom_client as aevom_client
from app.aevom_client import AevomClient, AevomError
from app.sandbox import SandboxContext, execute_code


class TestRdkitSanitizeAndHints:
    def test_sanitize_mol_repairs_rwmol_ring_info(self):
        pytest.importorskip("rdkit")
        ctx = SandboxContext(
            session_token="tok", backend_url="http://backend:8000", allowed_refs=set()
        )
        code = (
            "from rdkit import Chem\n"
            "from rdkit.Chem import Descriptors\n"
            "mol = Chem.MolFromSmiles('c1ccccc1')\n"
            "rw = Chem.RWMol(mol)\n"
            "idx = rw.AddAtom(Chem.Atom(9))\n"
            "rw.AddBond(0, idx, Chem.BondType.SINGLE)\n"
            "clean = aevom.sanitize_mol(rw)\n"
            "pat = Chem.MolFromSmarts('Fc1ccccc1')\n"
            "result = [clean.HasSubstructMatch(pat), round(Descriptors.MolWt(clean), 2)]\n"
        )
        res = execute_code(code, sandbox_context=ctx)
        assert res["success"] is True, res["error"]
        assert res["result"] == [True, 96.1]

    def test_sanitize_mol_reports_valence_defect_as_aevom_error(self):
        pytest.importorskip("rdkit")
        client = AevomClient(session_token="tok", backend_url="http://backend:8000")
        from rdkit import Chem

        raw = Chem.MolFromSmiles("C(F)(F)(F)(F)F", sanitize=False)
        with pytest.raises(AevomError, match="Molecule sanitization failed"):
            client.sanitize_mol(raw)

    def test_uninitialized_ring_info_crash_appends_actionable_hint(self):
        pytest.importorskip("rdkit")
        code = (
            "from rdkit import Chem\n"
            "raw = Chem.MolFromSmiles('c1ccccc1', sanitize=False)\n"
            "result = raw.GetRingInfo().NumAtomRings(0)\n"
        )
        res = execute_code(code)
        assert res["success"] is False
        assert "RingInfo not initialized" in res["error"]
        assert "aevom.sanitize_mol(mol)" in res["error"]

    def test_kekulize_or_valence_crash_appends_actionable_hint(self):
        pytest.importorskip("rdkit")
        code = (
            "from rdkit import Chem\n"
            "raw = Chem.MolFromSmiles('c1cccc1', sanitize=False)\n"
            "Chem.SanitizeMol(raw)\n"
        )
        res = execute_code(code)
        assert res["success"] is False
        assert "Hint:" in res["error"]
        assert "aevom.sanitize_mol(mol)" in res["error"]


class TestPubchempyBlockedInSandbox:
    @pytest.mark.parametrize(
        "stmt",
        [
            "import pubchempy as pcp",
            "from pubchempy import get_compounds",
        ],
    )
    def test_raw_pubchempy_import_directs_to_aevom_helpers(self, stmt):
        res = execute_code(stmt)
        assert res["success"] is False
        assert "zero-egress sandbox" in res["error"]
        assert "aevom.search_pubchem" in res["error"]
        assert "aevom.download_pubchem_sdf" in res["error"]


class TestTrajectorySelectionWarning:
    def test_warns_when_unselected_trajectory_exceeds_thresholds(
        self, monkeypatch, capsys
    ):
        monkeypatch.setattr(aevom_client, "TRAJECTORY_UNSELECTED_WARN_ATOMS", 5)
        monkeypatch.setattr(aevom_client, "TRAJECTORY_UNSELECTED_WARN_COORDS", 50)

        aevom_client._warn_unselected_solvent_trajectory(
            n_frames=20, n_atoms=10, selection=None, stride=1
        )
        out = capsys.readouterr().out
        assert "Warning: loading 20 frames x 10 atoms without an atom selection" in out
        assert "selection='protein'" in out
        assert "aevom.iter_trajectory" in out

        # When an explicit selection is provided, no warning is emitted.
        aevom_client._warn_unselected_solvent_trajectory(
            n_frames=20, n_atoms=10, selection="water and name O", stride=1
        )
        assert capsys.readouterr().out == ""


class TestBackendProxiedExternalLookups:
    def test_all_four_lookups_route_through_backend_sandbox_api(self, monkeypatch):
        recorded: list[dict] = []

        class FakeResponse:
            def __init__(self, body: dict):
                self._buf = io.BytesIO(json.dumps(body).encode("utf-8"))

            def read(self) -> bytes:
                return self._buf.read()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=30):
            payload = json.loads(req.data.decode("utf-8")) if req.data else None
            headers = {k.lower(): v for k, v in req.header_items()}
            recorded.append(
                {
                    "url": req.full_url,
                    "method": req.get_method(),
                    "session": headers.get("x-sandbox-session"),
                    "payload": payload,
                }
            )
            if req.full_url.endswith("/api/sandbox/pubchem/search"):
                if payload["name"] == "missing":
                    return FakeResponse({"found": False, "compound": None})
                return FakeResponse(
                    {
                        "found": True,
                        "compound": {
                            "cid": 2244,
                            "name": "aspirin",
                            "isomeric_smiles": "CC(=O)Oc1ccccc1C(=O)O",
                            "inchi": "InChI=1S/...",
                            "inchi_key": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                        },
                    }
                )
            if req.full_url.endswith("/api/sandbox/pubchem/properties"):
                return FakeResponse(
                    {
                        "found": True,
                        "properties": {
                            "molecular_weight": 180.16,
                            "tpsa": 63.6,
                            "charge": 0,
                        },
                    }
                )
            if req.full_url.endswith("/api/sandbox/pubchem/sdf"):
                return FakeResponse({"success": True, "reference": "sdf_deadbeef"})
            if req.full_url.endswith("/api/sandbox/rcsb/ccd"):
                return FakeResponse({"found": True, "ccd_code": "STI"})
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
        client = AevomClient(session_token="sess_tok_99", backend_url="http://backend:8000")

        hit = client.search_pubchem("aspirin")
        assert hit["cid"] == 2244
        assert client.search_pubchem("missing") is None

        props = client.get_pubchem_properties(2244)
        assert props["molecular_weight"] == 180.16

        sdf_ref = client.download_pubchem_sdf(2244, name="aspirin")
        assert sdf_ref == "sdf_deadbeef"
        assert "sdf_deadbeef" in client.allowed_refs

        ccd = client.lookup_ccd_code("imatinib")
        assert ccd == "STI"

        assert all(
            call["url"].startswith("http://backend:8000/api/sandbox/")
            and call["method"] == "POST"
            and call["session"] == "sess_tok_99"
            for call in recorded
        )
