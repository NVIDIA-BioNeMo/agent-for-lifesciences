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

"""Tests for the carve_ligand tool.

The service is stubbed: cutting a molecule is the rdkit suite's business. What
matters here is that each piece comes back as a stored reference a later tool can
take, that the answer says which pieces earn their place, and that the one thing
a caller most needs to hear -- "nothing was actually removed" -- is not buried.
"""

import json

import pytest

from api.storage import DataStorageService, InMemoryDataArtifactRepository
from api.tools.base import ContentType
from api.tools.carve_ligand import CarveLigandTool

MOLBLOCK = "\n     RDKit          3D\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n"


def piece(index: int, smiles: str, heavy: int, contacts=None) -> dict:
    return {
        "index": index,
        "smiles": smiles,
        "heavy_atoms": heavy,
        "atom_indices": list(range(heavy)),
        "centroid": [1.0, 2.0, 3.0],
        "contacts": contacts or [],
        "num_contacts": len(contacts or []),
        "cut_bonds": 1,
        "sdf": MOLBLOCK,
    }


def response(pieces: list[dict], **overrides) -> dict:
    payload = {
        "success": True,
        "ligand_smiles": "Nc1ncnc2c1ncn2C",
        "ligand_heavy_atoms": 32,
        "cut_scheme": "brics",
        "bonds_cut": 8,
        "pieces": pieces,
        "remnants": [],
        "contact_bearing": [p["index"] for p in pieces if p["contacts"]],
        "unattributed_contacts": [],
        "oversized_pieces": [],
        "warnings": [],
        "error": None,
    }
    payload.update(overrides)
    return payload


@pytest.fixture
def storage():
    return DataStorageService(repository=InMemoryDataArtifactRepository())


@pytest.fixture
def tool(storage):
    instance = CarveLigandTool()
    instance._storage = storage
    return instance


def stub(tool, payload, calls: list | None = None):
    async def _call(endpoint, method="POST", json_data=None, timeout=30.0, retries=0):
        if calls is not None:
            calls.append(json_data)
        if isinstance(payload, Exception):
            raise payload
        return payload

    tool._call_service = _call


async def complex_ref(storage) -> str:
    return await storage.store(
        "pdb", b"HETATM    1  C   LIG L   1       1.0   2.0   3.0\nEND\n"
    )


@pytest.mark.asyncio
class TestInputHandling:
    async def test_requires_a_structure(self, tool):
        result = await tool.execute({})
        assert result.content_type is ContentType.ERROR
        assert "structure_ref" in result.data

    async def test_rejects_a_multi_character_chain(self, tool, storage):
        ref = await complex_ref(storage)
        stub(tool, response([piece(0, "c1ccccc1", 6)]))
        result = await tool.execute({"structure_ref": ref, "ligand_chain": "LIG"})
        assert result.content_type is ContentType.ERROR
        assert "single letter" in result.data

    async def test_defaults_the_chain_to_l(self, tool, storage):
        ref = await complex_ref(storage)
        calls: list = []
        stub(tool, response([piece(0, "c1ccccc1", 6)]), calls)
        await tool.execute({"structure_ref": ref})
        assert calls[0]["ligand_chain"] == "L"

    async def test_an_invalid_reference_is_an_error(self, tool):
        stub(tool, response([]))
        result = await tool.execute({"structure_ref": "not-a-ref"})
        assert result.content_type is ContentType.ERROR
        assert "Invalid structure reference" in result.data

    async def test_sends_the_template_through(self, tool, storage):
        ref = await complex_ref(storage)
        template = await storage.store("sdf", MOLBLOCK.encode())
        calls: list = []
        stub(tool, response([piece(0, "c1ccccc1", 6)]), calls)
        await tool.execute({"structure_ref": ref, "template_ref": template})
        assert "template_smiles" in calls[0]

    async def test_sends_contact_keys_through(self, tool, storage):
        ref = await complex_ref(storage)
        calls: list = []
        stub(tool, response([piece(0, "c1ccccc1", 6)]), calls)
        await tool.execute(
            {"structure_ref": ref, "contacts": ["A:188:hbond", "A:223:hbond"]}
        )
        assert calls[0]["contact_keys"] == ["A:188:hbond", "A:223:hbond"]

    async def test_a_service_error_is_reported(self, tool, storage):
        ref = await complex_ref(storage)
        stub(tool, {"success": False, "error": "Nothing to cut"})
        result = await tool.execute({"structure_ref": ref})
        assert result.content_type is ContentType.ERROR
        assert "Nothing to cut" in result.data


@pytest.mark.asyncio
class TestWhatComesBack:
    async def test_every_piece_becomes_a_reference(self, tool, storage):
        # This is the handoff: fragment_link takes fragment_sdf_refs, so a piece
        # that is not a reference is a piece that cannot be used.
        ref = await complex_ref(storage)
        stub(
            tool,
            response([piece(0, "Nc1ncnc2[nH]cnc12", 10), piece(1, "C1CCCCC1", 6)]),
        )
        result = await tool.execute({"structure_ref": ref})
        assert len(result.metadata["piece_refs"]) == 2
        for reference in result.metadata["piece_refs"]:
            assert await storage.exists(reference)
            assert (await storage.retrieve(reference)).decode() == MOLBLOCK

    async def test_the_reference_carries_what_the_piece_is(self, tool, storage):
        ref = await complex_ref(storage)
        stub(tool, response([piece(0, "C1CCCCC1", 6, ["A:170:hydrophobic"])]))
        result = await tool.execute({"structure_ref": ref})
        stored = result.metadata["piece_refs"][0]
        _, metadata = await storage.retrieve_with_metadata(stored)
        assert metadata["piece_smiles"] == "C1CCCCC1"
        assert metadata["contacts"] == ["A:170:hydrophobic"]
        assert metadata["source"] == "carve_ligand"

    async def test_names_the_pieces_that_make_contacts(self, tool, storage):
        ref = await complex_ref(storage)
        stub(
            tool,
            response(
                [
                    piece(0, "Nc1ncnc2[nH]cnc12", 10, ["A:188:hbond"]),
                    piece(1, "CCC", 3),
                ]
            ),
        )
        result = await tool.execute({"structure_ref": ref})
        assert "worth pinning" in result.data
        assert "fragment_sdf_refs" in result.data
        assert len(result.metadata["contact_bearing_refs"]) == 1

    async def test_warns_that_these_pieces_came_from_the_reference(
        self, tool, storage
    ):
        # Found by a scored run, not by inspection. On `smdd_003_5MW4_0` the
        # agent carved the reference, bridged the keepers with the novelty
        # reference and the task's bounds correctly supplied on every call,
        # cleared the interaction gate at 0.833 -- and lost the task at Tanimoto
        # 0.553 against a 0.5 ceiling. The gates had screened what fragment_link
        # assembled; the submitted molecule was edited afterwards and never
        # re-checked. So the advice has to name both halves.
        ref = await complex_ref(storage)
        stub(tool, response([piece(0, "Nc1ncnc2[nH]cnc12", 10, ["A:188:hbond"])]))
        result = await tool.execute({"structure_ref": ref})
        assert "novelty_reference_ref" in result.data
        assert "molecule_gates" in result.data
        assert "edited" in result.data

    async def test_no_novelty_warning_without_contact_bearing_pieces(
        self, tool, storage
    ):
        # Nothing to bridge means nothing to warn about, and the advice would
        # crowd out the one that matters: supply the contacts.
        ref = await complex_ref(storage)
        stub(tool, response([piece(0, "c1ccccc1", 6)]))
        result = await tool.execute({"structure_ref": ref})
        assert "novelty_reference_ref" not in result.data

    async def test_says_when_no_contacts_were_supplied(self, tool, storage):
        # Otherwise an empty contact list reads as "no piece matters".
        ref = await complex_ref(storage)
        stub(tool, response([piece(0, "c1ccccc1", 6)]))
        result = await tool.execute({"structure_ref": ref})
        assert "plip_interactions" in result.data

    async def test_an_unplaceable_contact_is_reported(self, tool, storage):
        ref = await complex_ref(storage)
        stub(
            tool,
            response([piece(0, "c1ccccc1", 6)], unattributed_contacts=["A:999:hbond"]),
        )
        result = await tool.execute({"structure_ref": ref})
        assert "could not be placed" in result.data
        assert "A:999:hbond" in result.data

    async def test_a_warning_is_surfaced(self, tool, storage):
        # "Nothing was actually removed" is the one thing a caller must not miss.
        ref = await complex_ref(storage)
        stub(
            tool,
            response(
                [piece(0, "CCc1ccc2ccccc2c1", 12)],
                warnings=["nothing was actually removed"],
                oversized_pieces=[0],
            ),
        )
        result = await tool.execute({"structure_ref": ref})
        assert "nothing was actually removed" in result.data


class TestSchema:
    def test_declares_the_structure_reference(self, tool):
        params = tool.get_schema()["function"]["parameters"]
        assert params["properties"]["structure_ref"]["x-aevom-reference"]["data_type"] == "pdb"
        assert params["required"] == ["structure_ref"]

    def test_says_what_it_is_for(self, tool):
        description = tool.get_schema()["function"]["description"]
        assert "KEEP THE POSE" in description
        assert "fragment_link" in description

    def test_warns_that_a_pdb_has_no_bond_orders(self, tool):
        # Without the template every aromatic ring comes back saturated, which
        # is a silently wrong answer rather than a failure.
        description = tool.get_schema()["function"]["description"]
        assert "no bond orders" in description
