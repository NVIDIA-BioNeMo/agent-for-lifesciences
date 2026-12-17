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

"""Tests for SDF record indexing.

The contract the backend relies on: slicing the file at the reported offsets
gives back each record's original bytes, the slices reassemble the file
exactly, and a bad record keeps its number.
"""

import base64

import pytest
from fastapi.testclient import TestClient
from rdkit import Chem
from rdkit.Chem import AllChem

from app import sdf_records
from app.main import app
from app.sdf_records import SdfTooLargeError, index_sdf

client = TestClient(app)


def molblock(smiles: str, name: str = "", embed: bool = False, v3000: bool = False) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if embed:
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=7)
    mol.SetProp("_Name", name)
    return Chem.MolToV3KMolBlock(mol) if v3000 else Chem.MolToMolBlock(mol)


def record(block: str, **fields: str) -> str:
    body = "".join(f">  <{key}>\n{value}\n\n" for key, value in fields.items())
    return block + body + "$$$$\n"


def slices(data: bytes, index) -> list[bytes]:
    return [data[r.byte_start : r.byte_end] for r in index.records]


def assert_reassembles(data: bytes, index) -> None:
    assert b"".join(slices(data, index)) == data


def test_a_library_is_indexed_record_by_record():
    text = (
        record(molblock("CCO", "ethanol"), ID="E1")
        + record(molblock("c1ccccc1", "benzene"))
        + record(molblock("CC(=O)Oc1ccccc1C(=O)O", "aspirin"), IC50="12.5")
    )
    data = text.encode()
    index = index_sdf(data)

    assert index.num_records == 3
    assert index.kind == "library"
    assert [r.record for r in index.records] == [1, 2, 3]
    assert [r.name for r in index.records] == ["ethanol", "benzene", "aspirin"]
    assert index.records[1].smiles == "c1ccccc1"
    assert index.records[2].properties == {"IC50": "12.5"}
    assert all(r.inchikey and len(r.inchikey) == 27 for r in index.records)
    assert_reassembles(data, index)
    # Each slice is a complete record on its own.
    assert Chem.MolFromMolBlock(slices(data, index)[2].decode()) is not None


def test_conformers_of_one_molecule_are_an_ensemble():
    text = record(molblock("CCCCO", "c1", embed=True)) + record(molblock("CCCCO", "c2", embed=True))
    index = index_sdf(text.encode())
    assert index.kind == "ensemble"
    assert all(r.has_3d for r in index.records)
    # Explicit hydrogens in the file do not leak into the SMILES.
    assert [r.smiles for r in index.records] == ["CCCCO", "CCCCO"]


def test_a_2d_record_is_not_reported_as_3d():
    index = index_sdf(record(molblock("CCO")).encode())
    assert index.records[0].has_3d is False


def test_a_bad_record_keeps_its_place():
    # Pentavalent carbon: parses unsanitized, fails sanitization.
    bad = Chem.MolFromSmiles("C", sanitize=False)
    bad = Chem.RWMol(bad)
    for _ in range(5):
        idx = bad.AddAtom(Chem.Atom(9))
        bad.AddBond(0, idx, Chem.BondType.SINGLE)
    bad_block = Chem.MolToMolBlock(bad, kekulize=False)
    text = record(molblock("CCO", "first")) + record(bad_block) + record(molblock("CCN", "third"))
    data = text.encode()
    index = index_sdf(data)

    assert index.num_records == 3
    assert index.records[1].error and "Sanitization" in index.records[1].error
    assert index.records[1].smiles is None
    assert index.records[2].name == "third"
    assert index.records[2].record == 3
    assert_reassembles(data, index)


def test_v3000_records_are_indexed():
    text = record(molblock("CCN", "amine", v3000=True)) + record(molblock("CCO", "alcohol"))
    index = index_sdf(text.encode())
    assert [r.smiles for r in index.records] == ["CCN", "CCO"]


def test_crlf_line_endings_keep_exact_offsets():
    data = (record(molblock("CCO", "a")) + record(molblock("CCN", "b"))).replace("\n", "\r\n").encode()
    index = index_sdf(data)
    assert index.num_records == 2
    assert [r.smiles for r in index.records] == ["CCO", "CCN"]
    assert_reassembles(data, index)


def test_a_blank_title_falls_back_to_an_id_field_then_the_index():
    text = record(molblock("CCO", ""), ID="CHEMBL545") + record(molblock("CCN", ""))
    index = index_sdf(text.encode())
    assert [r.name for r in index.records] == ["CHEMBL545", "record 2"]


def test_latin1_sd_fields_do_not_shift_offsets():
    data = (
        record(molblock("CCO", "a"), note="caf\xe9").encode("latin-1")
        + record(molblock("CCN", "b")).encode()
    )
    index = index_sdf(data)
    assert index.num_records == 2
    assert index.records[1].smiles == "CCN"
    assert_reassembles(data, index)


def test_a_final_record_without_a_terminator_is_kept():
    data = (record(molblock("CCO", "a")) + molblock("CCN", "b")).encode()
    index = index_sdf(data)
    assert index.num_records == 2
    assert index.records[1].name == "b"
    assert_reassembles(data, index)


def test_trailing_blank_lines_belong_to_the_last_record():
    data = (record(molblock("CCO", "a")) + record(molblock("CCN", "b")) + "\n\n").encode()
    index = index_sdf(data)
    assert index.num_records == 2
    assert_reassembles(data, index)


def test_the_record_limit_is_enforced(monkeypatch):
    monkeypatch.setattr(sdf_records, "MAX_RECORDS", 1)
    with pytest.raises(SdfTooLargeError):
        index_sdf((record(molblock("CCO")) + record(molblock("CCN"))).encode())


class TestEndpoint:
    def test_returns_offsets_and_descriptors(self):
        data = (record(molblock("CCO", "a")) + record(molblock("CCN", "b"))).encode()
        response = client.post("/sdf-records", json={"sdf_base64": base64.b64encode(data).decode()})
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["num_records"] == 2
        first, second = body["records"]
        assert data[first["byte_start"] : first["byte_end"]].startswith(b"a\n")
        assert second["byte_end"] == len(data)

    def test_bad_base64_is_a_400(self):
        response = client.post("/sdf-records", json={"sdf_base64": "not base64!"})
        assert response.status_code == 400

    def test_too_many_records_is_a_413(self, monkeypatch):
        monkeypatch.setattr(sdf_records, "MAX_RECORDS", 1)
        data = (record(molblock("CCO")) + record(molblock("CCN"))).encode()
        response = client.post("/sdf-records", json={"sdf_base64": base64.b64encode(data).decode()})
        assert response.status_code == 413
