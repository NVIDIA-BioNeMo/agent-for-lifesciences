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

"""A receptor holding exactly the residues it was told to keep, and nothing it was not."""

from __future__ import annotations

import asyncio

import pytest
from api.graph.workflows.pocket import PocketError, build_receptor, parse_structure


def _line(serial, name, resname, chain, number, x, record="ATOM", element=None):
    element = element or name[0]
    return (f"{record:<6}{serial:5d} {name:<4} {resname:>3} {chain}{number:4d}    "
            f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 20.00          {element:>2}")


def complex_pdb() -> str:
    """Chains A and B of protein, a ligand, a haem, a zinc, and waters in three places."""
    rows, serial = [], 1
    for chain, start in (("A", 0.0), ("B", 50.0)):
        for i, name in enumerate(("ALA", "SER", "GLY")):
            for atom in ("N", "CA", "C", "O"):
                rows.append(_line(serial, atom, name, chain, i + 1, start + 4.0 * i))
                serial += 1
    hetero = [("C1", "LIG", "A", 900, 20.0, "C"), ("FE", "HEM", "A", 601, 22.0, "FE"),
              ("ZN", "ZN", "A", 701, 24.0, "ZN"), ("O", "HOH", "A", 620, 26.0, "O"),
              ("O", "HOH", "S", 16, 28.0, "O"), ("O", "HOH", "S", 17, 30.0, "O"),
              ("O", "HOH", "W", 1, 32.0, "O")]
    for name, resname, chain, number, x, element in hetero:
        rows.append(_line(serial, name, resname, chain, number, x, record="HETATM", element=element))
        serial += 1
    return "\n".join(rows + ["END"]) + "\n"


def _hetero(text):
    model = parse_structure(text)
    return sorted(f"{r.get_parent().id}/{r.get_resname().strip()}{r.id[1]}"
                  for ch in model for r in ch if r.id[0] != " ")


def test_exactly_the_named_waters_are_kept_including_one_in_its_own_chain():
    text, report = build_receptor(parse_structure(complex_pdb()), keep=["A/HOH620", "S/16"], keep_metals=False)
    assert _hetero(text) == ["A/HOH620", "S/HOH16"]
    assert report["kept"]["waters"] == ["A/HOH620", "S/HOH16"]
    assert report["removed"]["waters"] == 2


def test_the_ligand_is_stripped_unless_kept_and_metals_kept_by_default():
    text, _report = build_receptor(parse_structure(complex_pdb()))
    assert "LIG" not in text and "HEM" not in text
    assert _hetero(text) == ["A/ZN701"]
    text, _ = build_receptor(parse_structure(complex_pdb()), keep=["A/HEM601"], keep_metals=False)
    assert _hetero(text) == ["A/HEM601"]


def test_an_unknown_label_is_refused_with_the_labels_that_exist():
    with pytest.raises(PocketError) as info:
        build_receptor(parse_structure(complex_pdb()), keep=["A/HOH999"])
    assert "A/HOH999" in str(info.value) and "S/HOH16" in str(info.value)


def test_a_chain_holding_a_kept_water_is_kept_when_only_the_protein_was_asked_for():
    text, report = build_receptor(parse_structure(complex_pdb()), chains=["A"], keep=["S/HOH17"])
    assert "S/HOH17" in _hetero(text)
    assert report["chains"] == ["A", "S"]
    assert not any(line[21] == "B" for line in text.splitlines() if line.startswith("ATOM"))


def test_the_waters_conserved_waters_writes_on_chain_w_can_be_named():
    text, _ = build_receptor(parse_structure(complex_pdb()), keep=["W/HOH1"], keep_metals=False)
    assert _hetero(text) == ["W/HOH1"]


def test_keep_waters_all():
    text, _ = build_receptor(parse_structure(complex_pdb()), keep_waters="all", keep_metals=False)
    assert sum(1 for name in _hetero(text) if "HOH" in name) == 4


def test_the_tool_runs_end_to_end():
    from api.storage import DataStorageService, InMemoryDataArtifactRepository
    from api.storage.scoped import SessionScopedStorage
    from api.tools.base import ContentType, _storage_ctx
    from api.tools.prepare_receptor import PrepareReceptorTool

    store = SessionScopedStorage(DataStorageService(repository=InMemoryDataArtifactRepository(), blobs=None), "s")
    token = _storage_ctx.set(store)
    try:
        ref = asyncio.run(store.store("pdb", complex_pdb().encode()))
        tool = PrepareReceptorTool()
        result = asyncio.run(tool.execute({"structure_ref": ref, "chains": ["A"], "keep_waters": ["A/HOH620"]}))
        assert result.content_type == ContentType.TEXT, result.data
        assert result.metadata["kept"]["waters"] == ["A/HOH620"]
        assert "remove_water=false" in result.data
        stored = asyncio.run(store.retrieve(result.metadata["receptor_ref"])).decode()
        assert _hetero(stored) == ["A/HOH620", "A/ZN701"]

        refused = asyncio.run(tool.execute({"structure_ref": ref, "keep_waters": ["A/HOH1"]}))
        assert refused.content_type == ContentType.ERROR and "S/HOH16" in refused.data
        bad = asyncio.run(tool.execute({"structure_ref": ref, "keep_waters": "some"}))
        assert bad.content_type == ContentType.ERROR
    finally:
        _storage_ctx.reset(token)
