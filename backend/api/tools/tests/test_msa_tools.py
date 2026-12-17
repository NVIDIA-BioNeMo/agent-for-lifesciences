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

"""How msa_search, boltz2 and openfold3 get their alignments.

The search itself is a fake that counts calls: what is under test is which
chains ask for one, what lands in the folding request, and what the result says
each chain was folded with.
"""

import json

import httpx
import pytest

from api.msa import Alignment, MsaError
from api.msa.backends import BACKENDS
from api.storage import DataStorageService, InMemoryDataArtifactRepository
from api.tools.base import ContentType
from api.tools.boltz2 import Boltz2Tool
from api.tools.msa_search import MSASearchTool
from api.tools.openfold import OpenFold3Tool

SEQUENCE = "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
OTHER = "GSHMSLFDFFKNKGSAAATAGLEKV"
SEARCHED = f">query\n{SEQUENCE}\n>hit1\n{SEQUENCE}\n>hit2\n{SEQUENCE}\n"
SUPPLIED = f">query\n{SEQUENCE}\n>mine\n{SEQUENCE}\n"


class FakeBackend:
    name = "nim"
    calls: list[str] = []
    error: Exception | None = None

    def params(self):
        return {"fake": True}

    async def search(self, sequence):
        FakeBackend.calls.append(sequence)
        if FakeBackend.error is not None:
            raise FakeBackend.error
        return Alignment(a3m=f">query\n{sequence}\n>hit1\n{sequence}\n>hit2\n{sequence}\n")


@pytest.fixture
def search(monkeypatch):
    FakeBackend.calls = []
    FakeBackend.error = None
    monkeypatch.setitem(BACKENDS, "nim", FakeBackend)
    monkeypatch.delenv("AEVOM_MSA_BACKEND", raising=False)
    monkeypatch.setattr("api.msa.service._get_redis", lambda: None)
    return FakeBackend


@pytest.fixture
def auto_default(monkeypatch):
    monkeypatch.setenv("AEVOM_MSA_DEFAULT", "auto")


@pytest.fixture
def storage():
    return DataStorageService(repository=InMemoryDataArtifactRepository())


@pytest.fixture
def wire(monkeypatch):
    """Answer every folding request with ``payload``; keep the last body sent."""

    def apply(payload):
        real_client = httpx.AsyncClient

        def handler(request):
            handler.body = json.loads(request.content)
            return httpx.Response(200, json=payload)

        handler.body = None

        def factory(*args, **kwargs):
            kwargs.pop("transport", None)
            return real_client(*args, transport=httpx.MockTransport(handler), **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", factory)
        return handler

    return apply


BOLTZ_RESPONSE = {
    "structures": [{"structure": "data_x\n#\n", "format": "mmcif", "name": "model_0"}],
    "confidence_scores": [0.8],
}
OPENFOLD_RESPONSE = {
    "outputs": [{"structures_with_scores": [{"structure": "data_x\n#\n", "confidence_score": 0.8}]}]
}


def _tool(cls, storage):
    instance = cls()
    instance._storage = storage
    instance._get_api_key = lambda: "test-key"
    return instance


@pytest.fixture
def boltz(storage):
    return _tool(Boltz2Tool, storage)


@pytest.fixture
def openfold(storage):
    return _tool(OpenFold3Tool, storage)


def boltz_alignment(polymer):
    return polymer.get("msa", {}).get("msa_search", {}).get("a3m", {}).get("alignment")


def openfold_alignment(molecule):
    a3m = molecule["msa"]["main_db"].get("a3m")
    return a3m["alignment"] if a3m else None


def is_error(result):
    return result.content_type == ContentType.ERROR


def message(result):
    if is_error(result):
        return result.data
    return result.metadata["message"]


async def stored_metadata(storage, reference):
    _, metadata = await storage.retrieve_with_metadata(reference)
    return metadata


@pytest.mark.asyncio
class TestMsaSearch:
    async def test_a_raw_sequence_is_searched_and_stored(self, search, storage):
        tool = _tool(MSASearchTool, storage)

        result = await tool.execute({"sequence": SEQUENCE.lower()})

        assert search.calls == [SEQUENCE]
        metadata = await stored_metadata(storage, result.data)
        assert metadata["backend"] == "nim" and metadata["num_sequences"] == 3
        assert metadata["cached"] is False
        assert "boltz2" in message(result) and "openfold3" in message(result)
        assert "plain-text A3M" in message(result)
        assert f"aevom.load_text('{result.data}')" in message(result)
        content, _ = await storage.retrieve_with_metadata(result.data)
        assert content.decode() == SEARCHED

    async def test_a_fasta_reference_uses_its_first_record(self, search, storage):
        tool = _tool(MSASearchTool, storage)
        ref = await storage.store(data_type="fasta", content=f">a\n{SEQUENCE}\n>b\n{OTHER}\n".encode())

        result = await tool.execute({"sequence_ref": ref})

        assert result.data.startswith("msa_")
        assert search.calls == [SEQUENCE]

    async def test_a_sequence_reference_keeps_its_gene_name(self, search, storage):
        tool = _tool(MSASearchTool, storage)
        ref = await storage.store(
            data_type="sequence", content=SEQUENCE.encode(), metadata={"gene_name": "EGFR"}
        )

        result = await tool.execute({"sequence_ref": ref})

        metadata = await stored_metadata(storage, result.data)
        assert metadata["gene_name"] == "EGFR"

    async def test_a_repeat_search_is_served_from_cache(self, search, storage):
        tool = _tool(MSASearchTool, storage)
        await tool.execute({"sequence": SEQUENCE})

        result = await tool.execute({"sequence": SEQUENCE})

        assert len(search.calls) == 1
        assert "(from cache)" in message(result)

    async def test_no_input_is_an_error(self, search, storage):
        result = await _tool(MSASearchTool, storage).execute({})

        assert is_error(result) and "sequence_ref" in message(result)

    async def test_a_failed_search_is_an_error(self, search, storage):
        search.error = MsaError("The ColabFold server is down for maintenance.")

        result = await _tool(MSASearchTool, storage).execute({"sequence": SEQUENCE})

        assert is_error(result) and "maintenance" in message(result)


@pytest.mark.asyncio
class TestBoltz2Msa:
    async def test_auto_gives_every_protein_chain_an_alignment(
        self, boltz, storage, search, wire, auto_default
    ):
        handler = wire(BOLTZ_RESPONSE)

        result = await boltz.execute(
            {
                "polymers": [
                    {"molecule_type": "protein", "sequence": SEQUENCE},
                    {"molecule_type": "dna", "sequence": "ATCGATCG"},
                    {"molecule_type": "protein", "sequence": OTHER},
                ]
            }
        )

        polymers = handler.body["polymers"]
        assert boltz_alignment(polymers[0]).startswith(f">query\n{SEQUENCE}")
        assert "msa" not in polymers[1]
        assert boltz_alignment(polymers[2]).startswith(f">query\n{OTHER}")
        assert search.calls == [SEQUENCE, OTHER]
        metadata = await stored_metadata(storage, result.data)
        assert [(c["chain_id"], c["source"], c["backend"]) for c in metadata["msa"]] == [
            ("A", "auto", "nim"),
            ("C", "auto", "nim"),
        ]
        assert "MSA for chain A: automatic, searched via nim (3 sequences)" in message(result)

    async def test_a_homodimer_searches_once(self, boltz, search, wire, auto_default):
        handler = wire(BOLTZ_RESPONSE)

        result = await boltz.execute(
            {
                "polymers": [
                    {"molecule_type": "protein", "sequence": SEQUENCE},
                    {"molecule_type": "protein", "sequence": SEQUENCE},
                ]
            }
        )

        assert search.calls == [SEQUENCE]
        assert all(boltz_alignment(p) for p in handler.body["polymers"])
        assert "chain B: automatic, cached" in message(result)
        metadata = await stored_metadata(boltz._storage, result.data)
        assert metadata["msa"][0]["reference"] == metadata["msa"][1]["reference"]

    async def test_none_folds_from_the_single_sequence(self, boltz, storage, search, wire, auto_default):
        handler = wire(BOLTZ_RESPONSE)

        result = await boltz.execute({"sequence": SEQUENCE, "msa": "none"})

        assert search.calls == []
        assert "msa" not in handler.body["polymers"][0]
        metadata = await stored_metadata(storage, result.data)
        assert metadata["msa"] == [{"chain_id": "A", "source": "none"}]

    async def test_the_deployment_default_applies_when_msa_is_omitted(self, boltz, search, wire):
        # conftest sets AEVOM_MSA_DEFAULT=none, standing in for a training run.
        handler = wire(BOLTZ_RESPONSE)

        await boltz.execute({"sequence": SEQUENCE})

        assert search.calls == []
        assert "msa" not in handler.body["polymers"][0]

    async def test_references_take_precedence_over_auto(self, boltz, storage, search, wire, auto_default):
        handler = wire(BOLTZ_RESPONSE)
        top = await storage.store(data_type="msa", content=SUPPLIED.encode())
        own = await storage.store(data_type="msa", content=SUPPLIED.replace("mine", "own").encode())

        result = await boltz.execute(
            {
                "polymers": [
                    {"molecule_type": "protein", "sequence": SEQUENCE, "msa_ref": own},
                    {"molecule_type": "protein", "sequence": SEQUENCE},
                    {"molecule_type": "protein", "sequence": OTHER},
                ],
                "msa_ref": top,
            }
        )

        polymers = handler.body["polymers"]
        assert ">own" in boltz_alignment(polymers[0])
        # The top-level ref goes to the first chain without one of its own.
        assert ">mine" in boltz_alignment(polymers[1])
        assert search.calls == [OTHER]
        metadata = await stored_metadata(storage, result.data)
        assert [c["source"] for c in metadata["msa"]] == ["explicit", "explicit", "auto"]
        assert [c.get("reference") for c in metadata["msa"][:2]] == [own, top]
        assert metadata["msa"][2]["reference"].startswith("msa_")

    async def test_a_failed_search_still_folds_and_says_so(
        self, boltz, storage, search, wire, auto_default
    ):
        handler = wire(BOLTZ_RESPONSE)
        search.error = MsaError("MSA Search API error (HTTP 503)")

        result = await boltz.execute({"sequence": SEQUENCE})

        assert not is_error(result)
        assert "msa" not in handler.body["polymers"][0]
        assert "Warning: Chain A: the automatic MSA search failed" in message(result)
        metadata = await stored_metadata(storage, result.data)
        assert metadata["msa"][0]["source"] == "none"
        assert "HTTP 503" in metadata["msa"][0]["warning"]

    async def test_a_rejected_request_does_not_search(self, boltz, search, wire, auto_default):
        wire(BOLTZ_RESPONSE)

        result = await boltz.execute({"sequence": SEQUENCE, "recycling_steps": 999})

        assert is_error(result)
        assert search.calls == []

    async def test_an_unknown_mode_is_rejected(self, boltz, search, wire):
        wire(BOLTZ_RESPONSE)

        result = await boltz.execute({"sequence": SEQUENCE, "msa": "paired"})

        assert is_error(result) and "auto, none" in message(result)


@pytest.mark.asyncio
class TestOpenFold3Msa:
    async def test_auto_replaces_the_placeholder_for_every_protein(
        self, openfold, storage, search, wire, auto_default
    ):
        handler = wire(OPENFOLD_RESPONSE)

        result = await openfold.execute(
            {
                "molecules": [
                    {"type": "protein", "sequence": SEQUENCE},
                    {"type": "protein", "sequence": OTHER},
                ],
                "output_format": "cif",
            }
        )

        molecules = handler.body["inputs"][0]["molecules"]
        assert openfold_alignment(molecules[0]).startswith(f">query\n{SEQUENCE}")
        assert openfold_alignment(molecules[1]).startswith(f">query\n{OTHER}")
        metadata = await stored_metadata(storage, result.data)
        assert [c["source"] for c in metadata["msa"]] == ["auto", "auto"]
        assert all(c["reference"].startswith("msa_") for c in metadata["msa"])
        assert "MSA for chain B: automatic" in message(result)

    async def test_none_keeps_the_single_sequence_placeholder(
        self, openfold, search, wire, auto_default
    ):
        handler = wire(OPENFOLD_RESPONSE)

        await openfold.execute({"sequence": SEQUENCE, "msa": "none", "output_format": "cif"})

        molecule = handler.body["inputs"][0]["molecules"][0]
        assert search.calls == []
        assert molecule["msa"]["main_db"]["csv"]["alignment"] == f"key,sequence\n-1,{SEQUENCE}"

    async def test_a_per_chain_reference_reaches_its_chain(
        self, openfold, storage, search, wire, auto_default
    ):
        handler = wire(OPENFOLD_RESPONSE)
        ref = await storage.store(data_type="msa", content=SUPPLIED.encode())

        await openfold.execute(
            {
                "molecules": [
                    {"type": "protein", "sequence": OTHER},
                    {"type": "protein", "sequence": SEQUENCE, "msa_ref": ref},
                ],
                "output_format": "cif",
            }
        )

        molecules = handler.body["inputs"][0]["molecules"]
        assert ">mine" in openfold_alignment(molecules[1])
        assert search.calls == [OTHER]

    async def test_a_reference_on_a_ligand_is_rejected(self, openfold, storage, search, wire):
        wire(OPENFOLD_RESPONSE)
        ref = await storage.store(data_type="msa", content=SUPPLIED.encode())

        result = await openfold.execute(
            {
                "molecules": [
                    {"type": "protein", "sequence": SEQUENCE},
                    {"type": "ligand", "smiles": "CCO", "msa_ref": ref},
                ],
                "output_format": "cif",
            }
        )

        assert is_error(result) and "protein chain" in message(result)


@pytest.mark.asyncio
async def test_query_only_alignment_is_explicit_without_changing_cache_policy(search, storage, monkeypatch):
    async def query_only(self, sequence):
        return Alignment(a3m=f">query\n{sequence}\n")
    monkeypatch.setattr(search, "search", query_only)
    result = await _tool(MSASearchTool, storage).execute({"sequence": SEQUENCE})
    assert not is_error(result)
    assert "query-only" in message(result)
    metadata = await stored_metadata(storage, result.data)
    assert metadata["query_only"] is True and metadata["num_sequences"] == 1
