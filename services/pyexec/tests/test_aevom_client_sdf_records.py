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

"""Multi-record SDFs in the sandbox.

``load_rdkit_mol`` used to return a library's first molecule and say nothing,
and the RDKit skill steered code towards splitting on ``$$$$`` by hand. Records
are now read with SDMolSupplier, numbered as the backend numbers them, and a
single-molecule reader refuses a file that holds several.
"""

import pytest
from rdkit import Chem

from app.aevom_client import AevomClient, AevomError, _looks_like_reference
from app.sandbox import execute_code, validate_code


def record(smiles: str, name: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    mol.SetProp("_Name", name)
    return Chem.MolToMolBlock(mol) + "$$$$\n"


# A pentavalent carbon: readable unsanitized, rejected by sanitization.
BAD = (
    "bad\n     RDKit          2D\n\n"
    "  6  5  0  0  0  0  0  0  0  0999 V2000\n"
    + "".join("    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n" for _ in range(6))
    + "".join(f"  1  {i}  1  0\n" for i in range(2, 7))
    + "M  END\n$$$$\n"
)

LIBRARY = record("CCO", "ethanol") + BAD + record("c1ccccc1", "benzene")


class _Stub(AevomClient):
    def __init__(self, payload: str):
        super().__init__(session_token="tok", backend_url="http://backend:8000")
        self._payload = payload.encode()
        self.fetched: list[str] = []

    def _fetch_data(self, reference):  # noqa: D102 - test double
        self.fetched.append(reference)
        return self._payload


class TestLoadSdfRecords:
    def test_every_record_comes_back_with_its_reference(self):
        records = _Stub(LIBRARY).load_sdf_records("sdf_ab12cd34")

        assert [ref for ref, _ in records] == ["sdf_ab12cd34:1", "sdf_ab12cd34:2", "sdf_ab12cd34:3"]
        assert Chem.MolToSmiles(records[0][1]) == "CCO"
        assert Chem.MolToSmiles(records[2][1]) == "c1ccccc1"

    def test_an_unreadable_record_keeps_its_number(self):
        records = _Stub(LIBRARY).load_sdf_records("sdf_ab12cd34")
        assert records[1] == ("sdf_ab12cd34:2", None)

    def test_a_record_reference_is_a_list_of_one(self):
        stub = _Stub(record("CCN", "amine"))
        records = stub.load_sdf_records("sdf_ab12cd34:5")
        assert [ref for ref, _ in records] == ["sdf_ab12cd34:5"]
        assert stub.fetched == ["sdf_ab12cd34:5"]

    def test_explicit_hydrogens_are_kept_unless_asked(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("C"))
        text = Chem.MolToMolBlock(mol) + "$$$$\n"
        kept = _Stub(text).load_sdf_records("sdf_ab12cd34")[0][1]
        dropped = _Stub(text).load_sdf_records("sdf_ab12cd34", remove_hs=True)[0][1]
        assert (kept.GetNumAtoms(), dropped.GetNumAtoms()) == (5, 1)


class TestSingleMoleculeReaders:
    def test_load_rdkit_mol_refuses_a_library(self):
        with pytest.raises(AevomError, match=r"'sdf_ab12cd34:N' \(1-3\)"):
            _Stub(LIBRARY).load_rdkit_mol("sdf_ab12cd34")

    def test_load_rdkit_mol_reads_one_molecule(self):
        mol = _Stub(record("CCO", "ethanol")).load_rdkit_mol("sdf_ab12cd34:1")
        assert Chem.MolToSmiles(mol) == "CCO"

    def test_mol_from_sdf_refuses_a_library(self):
        with pytest.raises(AevomError, match="holds 3 molecules"):
            _Stub("").mol_from_sdf(LIBRARY)


def test_record_references_look_like_references():
    assert _looks_like_reference("sdf_ab12cd34:3")
    assert _looks_like_reference("sdf_ab12cd34")
    assert not _looks_like_reference("CCO")


class TestSdMolSupplierInTheSandbox:
    """The skill now tells the agent to use SDMolSupplier; the guards must let it."""

    CODE = (
        "from rdkit import Chem\n"
        "supplier = Chem.SDMolSupplier()\n"
        "supplier.SetData(sdf_text)\n"
        "result = [Chem.MolToSmiles(m) if m is not None else None for m in supplier]\n"
    )

    def test_the_scanner_accepts_it(self):
        ok, error = validate_code(self.CODE)
        assert ok, error

    def test_it_runs(self):
        result = execute_code(self.CODE, context={"sdf_text": record("CCO", "a") + record("CCN", "b")})
        assert result["success"] is True, result["error"]
        assert result["result"] == ["CCO", "CCN"]
