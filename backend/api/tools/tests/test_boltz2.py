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

"""Tests for the Boltz-2 builtin tool.

Follows the fixture pattern established in ``test_protein_design_nims.py``: stub
``_get_api_key`` (there is no key in CI) and intercept the wire with a mock
transport, so request construction, response parsing and the storage writes all
stay under test.

Two things get asserted harder than the rest, because they are the ways this tool
can fail silently rather than loudly. The MSA payload has to nest as
``msa.msa_search.a3m.alignment`` -- upstream's older ``data`` field 422s on the
validated NIM, and a request without an MSA still succeeds, just worse. And the
structure has to land as an ``mmcif`` artifact rather than a ``pdb`` one, since
storing mmCIF text under a ``pdb_`` ref is exactly the papering-over this tool
exists to avoid.
"""

import io
import json

import httpx
import numpy as np
import pytest

from api.storage import DataStorageService, InMemoryDataArtifactRepository
from api.tools.base import ContentType
from api.tools import budget
from api.tools.boltz2 import Boltz2Tool

SEQUENCE = "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
ASPIRIN = "CC(=O)OC1=CC=CC=C1C(=O)O"

# Minimal mmCIF, enough to be recognizable as the format and to differ between
# samples so ranking assertions mean something.
def _mmcif(tag: str) -> str:
    return f"data_{tag}\n#\n_atom_site.group_PDB\nATOM\n#\n"


A3M = f">query\n{SEQUENCE}\n>hit1\n{SEQUENCE}\n"


@pytest.fixture
def storage():
    return DataStorageService(repository=InMemoryDataArtifactRepository())


def json_response(payload: dict, status: int = 200):
    """A transport handler returning a fixed JSON payload.

    Records the request it saw, so tests can assert on the body the tool built.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        handler.request = request
        return httpx.Response(status, json=payload)

    handler.request = None
    return handler


@pytest.fixture
def patch_httpx(monkeypatch):
    """Swap in a mock transport, leaving the rest of the request path real."""

    def apply(handler):
        real_client = httpx.AsyncClient

        def factory(*args, **kwargs):
            kwargs.pop("transport", None)
            return real_client(*args, transport=httpx.MockTransport(handler), **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", factory)

    return apply


@pytest.fixture
def tool(storage):
    instance = Boltz2Tool()
    instance._storage = storage
    instance._get_api_key = lambda: "test-key"
    return instance


def one_structure(confidence: float = 0.87) -> dict:
    return {
        "structures": [
            {"structure": _mmcif("primary"), "format": "mmcif", "name": "model_0"}
        ],
        "confidence_scores": [confidence],
        "metrics": {"elapsed_ms": 41000},
    }


def sent_body(handler) -> dict:
    return json.loads(handler.request.content)


@pytest.mark.asyncio
class TestRequestConstruction:
    async def test_a_single_sequence_becomes_one_protein_polymer(
        self, tool, patch_httpx
    ):
        handler = json_response(one_structure())
        patch_httpx(handler)

        result = await tool.execute({"sequence": SEQUENCE})

        assert result.content_type == ContentType.DATA_REFERENCE
        body = sent_body(handler)
        assert body["polymers"] == [
            {"id": "A", "molecule_type": "protein", "sequence": SEQUENCE}
        ]
        assert "ligands" not in body

    async def test_the_output_format_is_pinned_to_mmcif(self, tool, patch_httpx):
        # mmcif is the only accepted value. Exposing it as a parameter would only
        # let the model choose a 422.
        handler = json_response(one_structure())
        patch_httpx(handler)

        await tool.execute({"sequence": SEQUENCE, "output_format": "pdb"})

        assert sent_body(handler)["output_format"] == "mmcif"

    async def test_the_poll_header_covers_affinity_runtime(self, tool, patch_httpx):
        handler = json_response(one_structure())
        patch_httpx(handler)

        await tool.execute({"sequence": SEQUENCE})

        assert handler.request.headers["NVCF-POLL-SECONDS"] == "300"
        assert handler.request.headers["Authorization"] == "Bearer test-key"

    async def test_a_sequence_reference_is_resolved(
        self, tool, storage, patch_httpx
    ):
        handler = json_response(one_structure())
        patch_httpx(handler)
        ref = await storage.store(data_type="sequence", content=SEQUENCE.encode())

        await tool.execute({"sequence_ref": ref})

        assert sent_body(handler)["polymers"][0]["sequence"] == SEQUENCE

    async def test_the_msa_nests_under_alignment_not_data(
        self, tool, storage, patch_httpx
    ):
        # `data` is the stale field name from upstream's older examples and 422s
        # on the validated NIM. This is the one payload shape worth pinning.
        handler = json_response(one_structure())
        patch_httpx(handler)
        msa_ref = await storage.store(data_type="msa", content=A3M.encode())

        await tool.execute({"sequence": SEQUENCE, "msa_ref": msa_ref})

        msa = sent_body(handler)["polymers"][0]["msa"]
        assert msa == {
            "msa_search": {"a3m": {"alignment": A3M, "format": "a3m", "rank": 0}}
        }

    async def test_the_top_level_msa_lands_on_the_first_protein_chain(
        self, tool, storage, patch_httpx
    ):
        handler = json_response(one_structure())
        patch_httpx(handler)
        msa_ref = await storage.store(data_type="msa", content=A3M.encode())

        await tool.execute(
            {
                "polymers": [
                    {"molecule_type": "dna", "sequence": "ATCGATCG"},
                    {"molecule_type": "protein", "sequence": SEQUENCE},
                ],
                "msa_ref": msa_ref,
            }
        )

        polymers = sent_body(handler)["polymers"]
        assert "msa" not in polymers[0]
        assert polymers[1]["msa"]["msa_search"]["a3m"]["alignment"] == A3M

    async def test_chain_ids_are_assigned_around_explicit_ones(
        self, tool, patch_httpx
    ):
        # An auto-assigned id must not collide with an id a later chain claims.
        handler = json_response(one_structure())
        patch_httpx(handler)

        await tool.execute(
            {
                "polymers": [
                    {"molecule_type": "protein", "sequence": SEQUENCE},
                    {"molecule_type": "protein", "sequence": SEQUENCE, "id": "A"},
                ]
            }
        )

        ids = [p["id"] for p in sent_body(handler)["polymers"]]
        assert ids == ["B", "A"]

    async def test_ligand_ids_avoid_the_polymer_ids(self, tool, patch_httpx):
        handler = json_response(one_structure())
        patch_httpx(handler)

        await tool.execute(
            {
                "polymers": [{"molecule_type": "protein", "sequence": SEQUENCE}],
                "ligands": [{"smiles": ASPIRIN}, {"ccd": "ATP", "id": "L1"}],
            }
        )

        body = sent_body(handler)
        assert [lig["id"] for lig in body["ligands"]] == ["L2", "L1"]
        assert body["ligands"][1]["ccd"] == "ATP"

    async def test_affinity_settings_are_only_sent_when_asked_for(
        self, tool, patch_httpx
    ):
        handler = json_response(one_structure())
        patch_httpx(handler)

        await tool.execute(
            {"sequence": SEQUENCE, "ligands": [{"smiles": ASPIRIN}]}
        )

        body = sent_body(handler)
        assert "sampling_steps_affinity" not in body
        assert "diffusion_samples_affinity" not in body

    async def test_affinity_settings_ride_along_with_the_flag(
        self, tool, patch_httpx
    ):
        handler = json_response(one_structure())
        patch_httpx(handler)

        await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN, "predict_affinity": True}],
                "diffusion_samples_affinity": 1,
            }
        )

        body = sent_body(handler)
        assert body["ligands"][0]["predict_affinity"] is True
        assert body["sampling_steps_affinity"] == 200
        assert body["diffusion_samples_affinity"] == 1

    async def test_modifications_templates_and_cyclic_are_forwarded(
        self, tool, storage, patch_httpx
    ):
        handler = json_response(one_structure())
        patch_httpx(handler)
        template_ref = await storage.store(
            data_type="pdb", content=b"ATOM      1  CA  GLY A   1\nEND\n"
        )

        await tool.execute(
            {
                "polymers": [
                    {
                        "molecule_type": "protein",
                        "sequence": SEQUENCE,
                        "cyclic": True,
                        "modifications": [{"ccd": "sep", "position": 3}],
                        "structural_templates": [
                            {"pdb_ref": template_ref, "name": "ref1"}
                        ],
                    }
                ],
            }
        )

        polymer = sent_body(handler)["polymers"][0]
        assert polymer["cyclic"] is True
        assert polymer["modifications"] == [{"ccd": "SEP", "position": 3}]
        template = polymer["structural_templates"][0]
        assert template["format"] == "pdb"
        assert template["name"] == "ref1"
        assert "ATOM" in template["structure"]

    async def test_an_mmcif_template_is_declared_as_cif(
        self, tool, storage, patch_httpx
    ):
        handler = json_response(one_structure())
        patch_httpx(handler)
        template_ref = await storage.store(
            data_type="mmcif", content=_mmcif("tpl").encode()
        )

        await tool.execute(
            {
                "polymers": [
                    {
                        "molecule_type": "protein",
                        "sequence": SEQUENCE,
                        "structural_templates": [{"pdb_ref": template_ref}],
                    }
                ]
            }
        )

        templates = sent_body(handler)["polymers"][0]["structural_templates"]
        assert templates[0]["format"] == "cif"

    async def test_pocket_and_bond_constraints_are_forwarded(
        self, tool, patch_httpx
    ):
        handler = json_response(one_structure())
        patch_httpx(handler)

        await tool.execute(
            {
                "polymers": [
                    {"molecule_type": "protein", "sequence": SEQUENCE, "id": "A"}
                ],
                "ligands": [{"smiles": ASPIRIN, "id": "L1"}],
                "constraints": [
                    {
                        "constraint_type": "pocket",
                        "binder": "L1",
                        "contacts": [{"id": "A", "residue_index": 12}],
                    },
                    {
                        "constraint_type": "bond",
                        "atoms": [
                            {"id": "A", "residue_index": 12, "atom_name": "SG"},
                            {"id": "L1", "residue_index": 1, "atom_name": "C1"},
                        ],
                    },
                ],
            }
        )

        constraints = sent_body(handler)["constraints"]
        assert constraints[0]["binder"] == "L1"
        assert constraints[0]["contacts"] == [{"id": "A", "residue_index": 12}]
        assert constraints[1]["atoms"][0]["atom_name"] == "SG"

    async def test_stringified_arrays_are_accepted(self, tool, patch_httpx):
        # LLMs regularly JSON-encode array arguments; a bare failure here would
        # look like the tool being broken.
        handler = json_response(one_structure())
        patch_httpx(handler)

        result = await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": json.dumps([{"smiles": ASPIRIN}]),
            }
        )

        assert result.content_type == ContentType.DATA_REFERENCE
        assert sent_body(handler)["ligands"][0]["smiles"] == ASPIRIN


@pytest.mark.asyncio
class TestValidation:
    async def _error(self, tool, arguments) -> str:
        result = await tool.execute(arguments)
        assert result.content_type == ContentType.ERROR
        return result.data

    async def _accepted(self, tool, arguments) -> None:
        """Assert the tool did not refuse these arguments.

        Not "did not error": with no API key the call still comes back a 401
        from the endpoint, and that is the point -- it got as far as the wire.
        """
        from api.tools.base import INVALID_ARGUMENTS

        result = await tool.execute(arguments)
        assert not (result.metadata or {}).get(INVALID_ARGUMENTS), result.data

    async def test_two_affinity_ligands_are_rejected_before_the_wire(self, tool):
        # The endpoint 422s on this, and the message does not say the limit is
        # one, so the model would retry the same request.
        message = await self._error(
            tool,
            {
                "sequence": SEQUENCE,
                "ligands": [
                    {"smiles": ASPIRIN, "predict_affinity": True},
                    {"ccd": "ATP", "predict_affinity": True},
                ],
            },
        )
        assert "one ligand per" in message
        assert "one call per ligand" in message

    async def test_the_names_the_model_reaches_for_are_accepted(self, tool):
        """Measured, not guessed: this is the shape traces actually contain.

        Across two 100-task benchmark runs the model wrote `type` for
        `constraint_type` 73 times, `residues` for `contacts` 67 times, and
        `chain`/`residue` for `id`/`residue_index` 61 times. The schema names
        them correctly and the model writes the domain's names anyway, and each
        rejection cost one of eight oracle calls.
        """
        await self._accepted(
            tool,
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN, "id": "L1"}],
                "constraints": [
                    {
                        "type": "pocket",
                        "ligand": "L1",
                        "residues": [{"chain": "A", "residue": 5}],
                    }
                ],
            },
        )

    async def test_boltz_yaml_shapes_are_accepted_too(self, tool):
        # Boltz's own YAML nests the kind and writes contacts as pairs, which is
        # the documentation the model has most likely seen.
        await self._accepted(
            tool,
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN, "id": "L1"}],
                "constraints": [{"pocket": {"binder": "L1", "contacts": [["A", 5]]}}],
            },
        )

    async def test_a_binder_given_as_an_object_names_the_same_chain(self, tool):
        await self._accepted(
            tool,
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN, "id": "L1"}],
                "constraints": [
                    {
                        "constraint_type": "pocket",
                        "binder": {"ligand": "L1"},
                        "contacts": [{"id": "A", "residue_index": 5}],
                    }
                ],
            },
        )

    async def test_an_omitted_molecule_type_is_read_off_an_unambiguous_sequence(self, tool):
        # Two-thirds of the polymers in the traces named a sequence and no type.
        await self._accepted(
            tool, {"polymers": [{"sequence": SEQUENCE}], "ligands": [{"smiles": ASPIRIN}]}
        )

    async def test_an_ambiguous_sequence_is_still_refused_rather_than_guessed(self, tool):
        # ACGT is a nucleic acid or a four-residue peptide, and guessing wrong
        # would silently fold the wrong molecule.
        message = await self._error(
            tool, {"polymers": [{"sequence": "ACGTACGTACGT"}], "ligands": [{"smiles": ASPIRIN}]}
        )

        assert "could be more than one" in message

    async def test_an_explicit_type_wins_over_its_alias(self, tool):
        message = await self._error(
            tool,
            {
                "polymers": [{"sequence": SEQUENCE, "molecule_type": "dna", "type": "protein"}],
                "ligands": [{"smiles": ASPIRIN}],
            },
        )
        # Validated as DNA, which an amino-acid sequence is not.
        assert "dna" in message.lower() or "alphabet" in message.lower()

    async def test_bare_residue_indices_take_the_chain_named_beside_them(self, tool):
        # `{"chain": "A", "residues": [22, 23]}` -- 38 calls in the traces.
        await self._accepted(
            tool,
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN, "id": "L1"}],
                "constraints": [
                    {"type": "pocket", "binder": "L1", "chain": "A", "residues": [3, 5]}
                ],
            },
        )

    async def test_bare_indices_with_no_chain_named_fall_to_the_only_polymer(self, tool):
        # `{"pocket": {"residue_indices": [22, 23]}}` -- 25 calls, and with one
        # protein in the request the residues cannot be anywhere else.
        await self._accepted(
            tool,
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN}],
                "constraints": [{"pocket": {"residue_indices": [3, 5]}}],
            },
        )

    async def test_a_chain_letter_glued_to_an_index_is_split(self, tool):
        await self._accepted(
            tool,
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN, "id": "L1"}],
                "constraints": [
                    {"constraint_type": "pocket", "binder": "L1", "contacts": ["A3", "A5"]}
                ],
            },
        )

    async def test_a_glued_index_prefers_the_longest_declared_chain_id(self):
        from api.tools.boltz2 import _normalise_residue_ref

        # L140 is chain L1 residue 40 when L1 exists, not chain L residue 140.
        assert _normalise_residue_ref("L140", {"A", "L1"}) == {"id": "L1", "residue_index": 40}
        assert _normalise_residue_ref("L140", {"A", "L"}) == {"id": "L", "residue_index": 140}

    async def test_a_single_ligand_is_assumed_to_be_the_binder(self, tool):
        # A pocket constraint steers a ligand, and with one in the request there
        # is only one thing it can be steering. 38 calls omitted it.
        await self._accepted(
            tool,
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN}],
                "constraints": [{"type": "pocket", "chain": "A", "residues": [3, 5]}],
            },
        )

    async def test_with_two_ligands_the_binder_is_still_required(self, tool):
        message = await self._error(
            tool,
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN, "id": "L1"}, {"ccd": "ATP", "id": "L2"}],
                "constraints": [{"type": "pocket", "chain": "A", "residues": [3, 5]}],
            },
        )

        assert "needs 'binder'" in message

    async def test_a_rejected_call_is_marked_so_the_budget_can_be_refunded(self, tool):
        from api.tools.base import INVALID_ARGUMENTS

        result = await tool.execute(
            {"sequence": SEQUENCE, "ligands": [{"smiles": ASPIRIN, "ccd": "ATP"}]}
        )

        assert result.content_type == ContentType.ERROR
        assert result.metadata.get(INVALID_ARGUMENTS) is True

    async def test_a_ligand_needs_exactly_one_of_smiles_and_ccd(self, tool):
        both = await self._error(
            tool,
            {"sequence": SEQUENCE, "ligands": [{"smiles": ASPIRIN, "ccd": "ATP"}]},
        )
        assert "not both" in both

        neither = await self._error(
            tool, {"sequence": SEQUENCE, "ligands": [{"id": "L1"}]}
        )
        assert "either 'smiles' or 'ccd'" in neither

    async def test_a_constraint_id_must_match_a_declared_chain(self, tool):
        message = await self._error(
            tool,
            {
                "polymers": [
                    {"molecule_type": "protein", "sequence": SEQUENCE, "id": "A"}
                ],
                "ligands": [{"smiles": ASPIRIN, "id": "L1"}],
                "constraints": [
                    {
                        "constraint_type": "pocket",
                        "binder": "LIG",
                        "contacts": [{"id": "A", "residue_index": 3}],
                    }
                ],
            },
        )
        assert "'LIG'" in message
        # The message names what is available, so the retry can be right.
        assert "A" in message and "L1" in message

    async def test_a_bond_constraint_needs_two_atoms(self, tool):
        message = await self._error(
            tool,
            {
                "polymers": [
                    {"molecule_type": "protein", "sequence": SEQUENCE, "id": "A"}
                ],
                "constraints": [
                    {
                        "constraint_type": "bond",
                        "atoms": [
                            {"id": "A", "residue_index": 1, "atom_name": "SG"}
                        ],
                    }
                ],
            },
        )
        assert "exactly two atoms" in message

    @pytest.mark.parametrize("chain_id", ["TOOLONG", "A-1", "A 1"])
    async def test_a_malformed_chain_id_is_rejected(self, tool, chain_id):
        message = await self._error(
            tool,
            {
                "polymers": [
                    {
                        "molecule_type": "protein",
                        "sequence": SEQUENCE,
                        "id": chain_id,
                    }
                ]
            },
        )
        assert "1-4 alphanumeric" in message

    @pytest.mark.parametrize("chain_id", ["A", "L1", "LIG1"])
    async def test_the_chain_id_shapes_upstream_uses_are_accepted(
        self, tool, patch_httpx, chain_id
    ):
        # The polymer docs say "single letter or 4-char alphanumeric", but every
        # upstream ligand example is two characters and the service takes them.
        # A stricter client-side rule would refuse valid requests.
        handler = json_response(one_structure())
        patch_httpx(handler)

        result = await tool.execute(
            {
                "polymers": [
                    {
                        "molecule_type": "protein",
                        "sequence": SEQUENCE,
                        "id": chain_id,
                    }
                ]
            }
        )

        assert result.content_type == ContentType.DATA_REFERENCE
        assert sent_body(handler)["polymers"][0]["id"] == chain_id

    async def test_a_duplicate_chain_id_is_rejected(self, tool):
        message = await self._error(
            tool,
            {
                "polymers": [
                    {"molecule_type": "protein", "sequence": SEQUENCE, "id": "A"},
                    {"molecule_type": "protein", "sequence": SEQUENCE, "id": "A"},
                ]
            },
        )
        assert "more than once" in message

    @pytest.mark.parametrize(
        "molecule_type,sequence,expected",
        [
            ("protein", "MKTXZ", "invalid characters"),
            ("dna", "ATCGU", "A, T, C, G"),
            ("rna", "AUCGT", "A, U, C, G"),
        ],
    )
    async def test_alphabets_are_checked_per_molecule_type(
        self, tool, molecule_type, sequence, expected
    ):
        message = await self._error(
            tool,
            {"polymers": [{"molecule_type": molecule_type, "sequence": sequence}]},
        )
        assert expected in message

    async def test_an_unknown_molecule_type_is_rejected(self, tool):
        message = await self._error(
            tool, {"polymers": [{"molecule_type": "peptide", "sequence": SEQUENCE}]}
        )
        assert "'protein', 'dna' or 'rna'" in message

    async def test_an_oversized_sequence_suggests_a_domain(self, tool):
        message = await self._error(
            tool, {"sequence": "A" * 4097, "polymers": []}
        )
        assert "4096" in message
        assert "domain" in message

    async def test_too_many_polymers_is_rejected(self, tool):
        message = await self._error(
            tool,
            {
                "polymers": [
                    {"molecule_type": "protein", "sequence": SEQUENCE}
                    for _ in range(13)
                ]
            },
        )
        assert "at most 12" in message

    @pytest.mark.parametrize(
        "field,value",
        [
            ("recycling_steps", 11),
            ("sampling_steps", 5),
            ("diffusion_samples", 26),
            ("step_scale", 9.0),
            ("sampling_steps_affinity", 1001),
            ("diffusion_samples_affinity", 11),
        ],
    )
    async def test_out_of_range_settings_name_the_field(self, tool, field, value):
        message = await self._error(
            tool, {"sequence": SEQUENCE, field: value}
        )
        assert field in message

    async def test_an_msa_on_a_dna_chain_is_rejected(self, tool, storage):
        msa_ref = await storage.store(data_type="msa", content=A3M.encode())
        message = await self._error(
            tool,
            {
                "polymers": [
                    {
                        "molecule_type": "dna",
                        "sequence": "ATCG",
                        "msa_ref": msa_ref,
                    }
                ]
            },
        )
        assert "protein chain" in message

    async def test_no_input_at_all_asks_for_the_right_thing(self, tool):
        message = await self._error(tool, {})
        assert "polymers" in message
        assert "sequence_ref" in message

    @pytest.mark.parametrize("ref", ["sequence_missing1", "not-a-ref"])
    async def test_a_bad_sequence_reference_points_at_the_producer(self, tool, ref):
        message = await self._error(tool, {"sequence_ref": ref})
        assert "fetch_protein_sequence" in message

    @pytest.mark.parametrize("ref", ["msa_missing1", "not-a-ref"])
    async def test_a_bad_msa_reference_points_at_msa_search(self, tool, ref):
        message = await self._error(tool, {"sequence": SEQUENCE, "msa_ref": ref})
        assert "msa_search" in message


@pytest.mark.asyncio
class TestOutputs:
    async def test_the_structure_is_stored_as_mmcif_not_pdb(
        self, tool, storage, patch_httpx
    ):
        # Storing mmCIF under a pdb_ ref is the shortcut this tool exists to
        # avoid; the ref prefix is what every downstream consumer dispatches on.
        patch_httpx(json_response(one_structure()))

        result = await tool.execute({"sequence": SEQUENCE})

        assert result.data.startswith("mmcif_")
        assert result.metadata["data_type"] == "mmcif"
        assert (await storage.retrieve(result.data)).decode() == _mmcif("primary")

    async def test_confidence_is_framed_to_pre_empt_biotite_mmcif_parsing(
        self, tool, storage, patch_httpx
    ):
        # A "mean confidence / pLDDT" question was answered by trying to parse the
        # mmCIF with biotite.structure.io.pdbx (wrong API) instead of reporting
        # this score. The message now says the score is the summary answer and
        # points per-residue reads at load_pdb_structure's temp_factor.
        patch_httpx(json_response(one_structure(confidence=0.77)))

        result = await tool.execute({"sequence": SEQUENCE})

        msg = result.metadata["message"]
        assert "mean-pLDDT equivalent" in msg
        assert "temp_factor" in msg
        assert "biotite" in msg

    async def test_the_highest_confidence_sample_is_primary(
        self, tool, storage, patch_httpx
    ):
        patch_httpx(
            json_response(
                {
                    "structures": [
                        {"structure": _mmcif("low")},
                        {"structure": _mmcif("best")},
                        {"structure": _mmcif("mid")},
                    ],
                    "confidence_scores": [0.41, 0.93, 0.66],
                }
            )
        )

        result = await tool.execute(
            {"sequence": SEQUENCE, "diffusion_samples": 3}
        )

        assert (await storage.retrieve(result.data)).decode() == _mmcif("best")
        assert result.metadata["confidence_score"] == 0.93
        # The others are kept, ranked, and named so the model can compare them.
        extras = result.metadata["outputs"]
        assert (await storage.retrieve(extras["structure_2"])).decode() == _mmcif(
            "mid"
        )
        assert (await storage.retrieve(extras["structure_3"])).decode() == _mmcif(
            "low"
        )
        assert extras["structure_2"] in result.metadata["message"]

    async def test_mismatched_confidence_scores_do_not_reorder_samples(
        self, tool, storage, patch_httpx
    ):
        # A scores list of a different length cannot be trusted positionally.
        # Keeping the response order beats attaching one sample's score to
        # another and promoting the wrong structure.
        patch_httpx(
            json_response(
                {
                    "structures": [
                        {"structure": _mmcif("first")},
                        {"structure": _mmcif("second")},
                    ],
                    "confidence_scores": [0.9],
                }
            )
        )

        result = await tool.execute({"sequence": SEQUENCE})

        assert (await storage.retrieve(result.data)).decode() == _mmcif("first")
        assert result.metadata["confidence_score"] is None

    async def test_affinity_appears_inline_and_in_metadata(
        self, tool, patch_httpx
    ):
        # Inline because the numbers are what the model reasons over; in
        # metadata because the findings ledger should not have to re-parse prose.
        patch_httpx(
            json_response(
                {
                    **one_structure(),
                    "affinities": {
                        "L1": {
                            # What the service really sends here is not a
                            # pIC50; see TestAffinityUnits below.
                            "affinity_pic50": [8.73],
                            "affinity_pred_value": [-0.4],
                            "affinity_probability_binary": [0.82],
                        }
                    },
                }
            )
        )

        result = await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": [
                    {"smiles": ASPIRIN, "id": "L1", "predict_affinity": True}
                ],
            }
        )

        assert result.metadata["affinity_pic50"] == 6.4
        assert result.metadata["affinity_log_ic50_um"] == -0.4
        assert result.metadata["affinity_binding_probability"] == 0.82
        message = result.metadata["message"]
        assert "pIC50: 6.40" in message
        assert "log10(IC50 in uM): -0.40" in message
        assert "0.82" in message

    async def test_pic50_is_derived_when_only_the_raw_value_comes_back(
        self, tool, patch_httpx
    ):
        # affinity_pred_value is log10(IC50 in uM), so pIC50 = 6 - value.
        patch_httpx(
            json_response(
                {
                    **one_structure(),
                    "affinities": {"L1": {"affinity_pred_value": [1.0]}},
                }
            )
        )

        result = await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": [
                    {"smiles": ASPIRIN, "id": "L1", "predict_affinity": True}
                ],
            }
        )

        assert result.metadata["affinity_pic50"] == pytest.approx(5.0)
        assert result.metadata["affinity_ic50_um"] == pytest.approx(10.0)

    async def test_affinity_is_labelled_as_an_estimate(self, tool, patch_httpx):
        # Reported as a measured IC50 it is actively misleading, and the model
        # will repeat whatever wording it is given.
        patch_httpx(
            json_response(
                {
                    **one_structure(),
                    "affinities": {"L1": {"affinity_pred_value": [-1.1]}},
                }
            )
        )

        result = await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": [
                    {"smiles": ASPIRIN, "id": "L1", "predict_affinity": True}
                ],
            }
        )

        message = result.metadata["message"]
        assert "not measured IC50 values" in message
        assert "ranking" in message

    async def test_a_missing_affinity_response_is_stated_not_silent(
        self, tool, patch_httpx
    ):
        patch_httpx(json_response(one_structure()))

        result = await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": [
                    {"smiles": ASPIRIN, "id": "L1", "predict_affinity": True}
                ],
            }
        )

        assert "no affinity values" in result.metadata["message"]

    async def test_a_pae_matrix_is_stored_as_an_array(
        self, tool, storage, patch_httpx
    ):
        pae = np.random.default_rng(0).random((8, 8)).tolist()
        patch_httpx(json_response({**one_structure(), "pae": pae}))

        result = await tool.execute(
            {"sequence": SEQUENCE, "write_full_pae": True}
        )

        pae_ref = result.metadata["outputs"]["pae"]
        assert pae_ref.startswith("array_")
        loaded = np.load(io.BytesIO(await storage.retrieve(pae_ref)))["data"]
        assert loaded.shape == (8, 8)
        assert np.allclose(loaded, np.asarray(pae, dtype=np.float32))
        assert "aevom.load_array" in result.metadata["message"]

    async def test_every_stored_reference_is_listed_in_metadata(
        self, tool, patch_httpx
    ):
        # The convention the storage strip and findings ledger read.
        pae = np.random.default_rng(1).random((8, 8)).tolist()
        patch_httpx(
            json_response(
                {
                    "structures": [
                        {"structure": _mmcif("a")},
                        {"structure": _mmcif("b")},
                    ],
                    "confidence_scores": [0.7, 0.6],
                    "pae": pae,
                }
            )
        )

        result = await tool.execute(
            {"sequence": SEQUENCE, "diffusion_samples": 2, "write_full_pae": True}
        )

        outputs = result.metadata["outputs"]
        assert set(outputs) == {"structure", "structure_2", "pae"}
        assert result.metadata["all_references"] == list(outputs.values())

    async def test_small_numeric_fields_do_not_become_references(
        self, tool, patch_httpx
    ):
        # A reference the model has to chase is worse than three numbers it can
        # read, so only genuinely large arrays are stored.
        patch_httpx(
            json_response({**one_structure(), "ptm": [0.81, 0.79, 0.80]})
        )

        result = await tool.execute({"sequence": SEQUENCE})

        assert "ptm" not in result.metadata["outputs"]

    async def test_the_message_routes_the_mmcif_to_the_right_next_tools(
        self, tool, patch_httpx
    ):
        # Without this the model either fails to display the structure or
        # converts it needlessly before viewing.
        patch_httpx(json_response(one_structure()))

        result = await tool.execute({"sequence": SEQUENCE})

        message = result.metadata["message"]
        assert "visualize_pdb" in message
        assert "convert_structure" in message
        assert "vina_dock" in message

    async def test_the_chain_layout_is_recorded_for_downstream_queries(
        self, tool, patch_httpx
    ):
        patch_httpx(json_response(one_structure()))

        result = await tool.execute(
            {
                "polymers": [
                    {"molecule_type": "protein", "sequence": SEQUENCE},
                    {"molecule_type": "dna", "sequence": "ATCGATCG"},
                ],
                "ligands": [{"smiles": ASPIRIN}],
            }
        )

        assert result.metadata["chain_ids"] == ["A", "B"]
        assert result.metadata["molecule_types"] == ["protein", "dna"]
        assert result.metadata["ligand_ids"] == ["L1"]
        assert result.metadata["protein_count"] == 1


@pytest.mark.asyncio
class TestTheServiceGetsToSpeak:
    """What the endpoint says about how it produced a number reaches the model.

    A deployment serving Boltz itself knows things the caller cannot see: that it
    folded from a single sequence because it had no alignment for that protein,
    or that it answered from a cheap tier whose ranking is trustworthy and whose
    absolute value is not.

    Dropping that was measurable. A benchmark run screened a molecule at one
    diffusion sample, read a binding probability of 0.38, and was later scored at
    ten samples as 0.89 -- failing on a gate it had actually cleared. The service
    returned "confirm a finalist at diffusion_samples=10 before relying on the
    value" with that very response, and nothing carried it to the model.
    """

    async def test_a_service_note_is_reported(self, tool, patch_httpx):
        payload = one_structure()
        payload["warnings"] = [
            "Co-folded at diffusion_samples=1 (screening tier).",
            "No multiple sequence alignment was available for chain A.",
        ]
        patch_httpx(json_response(payload))

        result = await tool.execute({"sequence": SEQUENCE})

        message = result.metadata["message"]
        assert "From the prediction service:" in message
        assert "screening tier" in message
        assert "No multiple sequence alignment" in message

    async def test_silence_stays_silent(self, tool, patch_httpx):
        patch_httpx(json_response(one_structure()))

        result = await tool.execute({"sequence": SEQUENCE})

        assert "From the prediction service" not in result.metadata["message"]

    async def test_empty_notes_are_not_rendered(self, tool, patch_httpx):
        payload = one_structure()
        payload["warnings"] = ["", "   "]
        patch_httpx(json_response(payload))

        result = await tool.execute({"sequence": SEQUENCE})

        assert "From the prediction service" not in result.metadata["message"]


class TestDeployment:
    """Where Boltz-2 lives, and how long Aevom will wait for it.

    Every other service-backed tool reads its endpoint from the environment;
    this one hardcoded the hosted NIM, so a deployment running Boltz-2 on a
    card it already owns had nowhere to say so. The wait matters for the same
    reason: the client timeout is derived from the poll, and a ten-sample
    co-fold takes a median of 527 s on a GV100 against a 300 s default -- long
    enough that Aevom would abandon the request *after* the GPU finished it.

    Both default to what they were, and both treat an empty value as unset,
    because a compose file declares more variables than it sets.
    """

    def test_the_hosted_nim_is_still_the_default(self, tool, monkeypatch):
        monkeypatch.delenv("BOLTZ2_API_URL", raising=False)

        assert tool.api_endpoint == (
            "https://health.api.nvidia.com/v1/biology/mit/boltz2/predict"
        )

    def test_an_endpoint_can_be_pointed_elsewhere(self, tool, monkeypatch):
        monkeypatch.setenv("BOLTZ2_API_URL", "http://boltz:8000/predict")

        assert tool.api_endpoint == "http://boltz:8000/predict"

    def test_an_empty_endpoint_means_the_default(self, tool, monkeypatch):
        monkeypatch.setenv("BOLTZ2_API_URL", "")

        assert "health.api.nvidia.com" in tool.api_endpoint

    @pytest.mark.asyncio
    async def test_the_wait_is_configurable(self, tool, patch_httpx, monkeypatch):
        import importlib

        from api.tools import boltz2

        monkeypatch.setenv("BOLTZ2_POLL_SECONDS", "1800")
        importlib.reload(boltz2)
        try:
            assert boltz2.POLL_SECONDS == 1800
        finally:
            monkeypatch.delenv("BOLTZ2_POLL_SECONDS", raising=False)
            importlib.reload(boltz2)
        assert boltz2.POLL_SECONDS == 300


@pytest.mark.asyncio
class TestPocketStrength:
    """A pocket constraint is a hint unless it is told to be a requirement.

    The hosted service rejects unknown fields outright -- `seed` comes back
    422 "Extra inputs are not permitted" -- so max_distance and force being
    accepted proves they are supported, and a decoy-pocket probe proves they
    are honoured: forcing the ligand at residues 1-5 moved the predicted
    affinity from +1.891 to +2.312 over three repeats each, against a
    within-condition spread of 0.08 and with no overlap.
    """

    async def test_a_pocket_is_advisory_unless_told_otherwise(self, tool, patch_httpx):
        handler = json_response(one_structure())
        patch_httpx(handler)

        await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN, "id": "L1"}],
                "constraints": [
                    {
                        "constraint_type": "pocket",
                        "binder": "L1",
                        "contacts": [{"id": "A", "residue_index": 3}],
                    }
                ],
            }
        )

        pocket = sent_body(handler)["constraints"][0]
        assert "max_distance" not in pocket
        assert "force" not in pocket

    async def test_a_forced_pocket_reaches_the_wire(self, tool, patch_httpx):
        handler = json_response(one_structure())
        patch_httpx(handler)

        await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN, "id": "L1"}],
                "constraints": [
                    {
                        "constraint_type": "pocket",
                        "binder": "L1",
                        "contacts": [{"id": "A", "residue_index": 3}],
                        "max_distance": 6.0,
                        "force": True,
                    }
                ],
            }
        )

        pocket = sent_body(handler)["constraints"][0]
        assert pocket["max_distance"] == 6.0
        assert pocket["force"] is True

    async def test_a_bond_constraint_gains_neither(self, tool, patch_httpx):
        handler = json_response(one_structure())
        patch_httpx(handler)

        await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN, "id": "L1"}],
                "constraints": [
                    {
                        "constraint_type": "bond",
                        "atoms": [
                            {"id": "A", "residue_index": 3, "atom_name": "SG"},
                            {"id": "L1", "residue_index": 1, "atom_name": "C1"},
                        ],
                        "max_distance": 6.0,
                        "force": True,
                    }
                ],
            }
        )

        bond = sent_body(handler)["constraints"][0]
        assert set(bond) == {"constraint_type", "atoms"}


def with_affinity(value: float = -1.0) -> dict:
    return {
        **one_structure(),
        "affinities": {"L1": {"affinity_pred_value": [value], "affinity_probability_binary": [0.8]}},
    }


AFFINITY_LIGAND = [{"smiles": ASPIRIN, "id": "L1", "predict_affinity": True}]


@pytest.mark.asyncio
class TestPocketForAffinity:
    """Where the affinity was predicted decides what it can be compared with.

    Replaying 65 benchmark submissions on the hosted service, the agent's
    readings sat +0.49 log units off a grader that pins the task's pocket
    (forced, 6 A). Pinning the same pocket moved them -0.31 +/- 0.05; the
    agent had sent no pocket in 34 of the 65 calls and its own residues in 12.
    """

    async def test_the_shorthand_becomes_a_forced_pocket_on_the_affinity_ligand(self, tool, patch_httpx):
        handler = json_response(with_affinity())
        patch_httpx(handler)

        await tool.execute({"sequence": SEQUENCE, "ligands": AFFINITY_LIGAND, "pocket": "A:3, A:4,A:10"})

        assert sent_body(handler)["constraints"] == [
            {
                "constraint_type": "pocket",
                "binder": "L1",
                "contacts": [
                    {"id": "A", "residue_index": 3},
                    {"id": "A", "residue_index": 4},
                    {"id": "A", "residue_index": 10},
                ],
                "max_distance": 6.0,
                "force": True,
            }
        ]

    async def test_the_shorthand_finds_the_only_ligand_without_an_id(self, tool, patch_httpx):
        handler = json_response(one_structure())
        patch_httpx(handler)

        await tool.execute({"sequence": SEQUENCE, "ligands": [{"smiles": ASPIRIN}], "pocket": ["A:3", "A5"]})

        pocket = sent_body(handler)["constraints"][0]
        assert pocket["binder"] == "L1"
        assert [c["residue_index"] for c in pocket["contacts"]] == [3, 5]

    async def test_shorthand_and_a_pocket_constraint_on_one_ligand_is_refused(self, tool, patch_httpx):
        handler = json_response(with_affinity())
        patch_httpx(handler)

        result = await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": AFFINITY_LIGAND,
                "pocket": "A:3",
                "constraints": [{"constraint_type": "pocket", "binder": "L1", "contacts": ["A:4"]}],
            }
        )

        assert result.content_type == ContentType.ERROR
        assert "both" in result.data
        assert handler.request is None

    async def test_the_shorthand_needs_a_ligand_to_steer(self, tool, patch_httpx):
        handler = json_response(one_structure())
        patch_httpx(handler)

        result = await tool.execute({"sequence": SEQUENCE, "pocket": "A:3"})

        assert result.content_type == ContentType.ERROR
        assert handler.request is None

    async def test_a_pocket_on_the_affinity_ligand_defaults_to_forced_at_6(self, tool, patch_httpx):
        handler = json_response(with_affinity())
        patch_httpx(handler)

        await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": AFFINITY_LIGAND,
                "constraints": [{"constraint_type": "pocket", "binder": "L1", "contacts": ["A:3"]}],
            }
        )

        pocket = sent_body(handler)["constraints"][0]
        assert pocket["force"] is True
        assert pocket["max_distance"] == 6.0

    async def test_an_explicit_hint_is_kept_and_flagged(self, tool, patch_httpx, storage):
        handler = json_response(with_affinity())
        patch_httpx(handler)

        result = await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": AFFINITY_LIGAND,
                "constraints": [
                    {"constraint_type": "pocket", "binder": "L1", "contacts": ["A:3"], "force": False}
                ],
            }
        )

        assert sent_body(handler)["constraints"][0]["force"] is False
        assert "was a hint (force=false)" in result.metadata["message"]

    async def test_affinity_without_a_pocket_says_so(self, tool, patch_httpx):
        patch_httpx(json_response(with_affinity()))

        result = await tool.execute({"sequence": SEQUENCE, "ligands": AFFINITY_LIGAND})

        message = result.metadata["message"]
        assert "No pocket constraint on L1" in message
        assert 'pocket="A:22, A:23, ...' in message

    async def test_a_pinned_pocket_draws_no_warning(self, tool, patch_httpx):
        patch_httpx(json_response(with_affinity()))

        result = await tool.execute({"sequence": SEQUENCE, "ligands": AFFINITY_LIGAND, "pocket": "A:3"})

        assert "Warning" not in result.metadata["message"]

    async def test_a_structure_without_affinity_draws_no_warning(self, tool, patch_httpx):
        patch_httpx(json_response(one_structure()))

        result = await tool.execute({"sequence": SEQUENCE, "ligands": [{"smiles": ASPIRIN}]})

        assert "pocket" not in result.metadata["message"].lower()

    async def test_a_residue_past_the_end_of_the_chain_is_refused_before_sending(self, tool, patch_httpx):
        handler = json_response(with_affinity())
        patch_httpx(handler)

        result = await tool.execute(
            {"sequence": SEQUENCE, "ligands": AFFINITY_LIGAND, "pocket": f"A:3, A:{len(SEQUENCE) + 1}"}
        )

        assert result.content_type == ContentType.ERROR
        assert f"which has {len(SEQUENCE)} residues" in result.data
        assert handler.request is None


@pytest.mark.asyncio
class TestAffinityUnits:
    """The two affinity numbers must agree, and they did not.

    pIC50 is -log10(IC50 in molar) and affinity_pred_value is log10(IC50 in
    micromolar), so the two sum to exactly 6 by definition. Measured over 700
    affinity read-outs in two full SMDD-Bench runs, the pIC50 this tool printed
    and the log10 it printed beside it summed to 8.14 on median and to 6.00
    zero times: the service's affinity_pic50 field is (6 - pred) * 1.364, a
    binding free energy in kcal/mol, and it was being relabelled. The model
    read the first number it was given, so it was reasoning about potency
    roughly 2.1 log units better than the model had predicted.
    """

    async def test_the_two_reported_numbers_sum_to_six(self, tool, patch_httpx):
        patch_httpx(
            json_response(
                {
                    **one_structure(),
                    # The kcal/mol-scaled value the service actually sends for
                    # a pred of -1.77: (6 + 1.77) * 1.364 = 10.59.
                    "affinities": {
                        "L1": {"affinity_pic50": [10.59], "affinity_pred_value": [-1.77]}
                    },
                }
            )
        )

        result = await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN, "id": "L1", "predict_affinity": True}],
            }
        )

        pic50 = result.metadata["affinity_pic50"]
        log_ic50 = result.metadata["affinity_log_ic50_um"]
        assert pic50 + log_ic50 == pytest.approx(6.0)
        assert pic50 == pytest.approx(7.77)

    async def test_the_service_field_is_not_echoed_as_a_pic50(self, tool, patch_httpx):
        patch_httpx(
            json_response(
                {
                    **one_structure(),
                    "affinities": {
                        "L1": {"affinity_pic50": [10.59], "affinity_pred_value": [-1.77]}
                    },
                }
            )
        )

        result = await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN, "id": "L1", "predict_affinity": True}],
            }
        )

        assert "10.59" not in result.metadata["message"]

    async def test_the_comparable_number_is_stated_first(self, tool, patch_httpx):
        """Whichever number leads is the one that gets reasoned about."""
        patch_httpx(
            json_response(
                {
                    **one_structure(),
                    "affinities": {"L1": {"affinity_pred_value": [-1.77]}},
                }
            )
        )

        result = await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN, "id": "L1", "predict_affinity": True}],
            }
        )

        message = result.metadata["message"]
        assert message.index("log10(IC50 in uM)") < message.index("pIC50")

    async def test_an_affinity_with_no_comparable_value_is_stated_not_silent(
        self, tool, patch_httpx
    ):
        """A response carrying only the service's own field says so.

        Every response observed in practice carries affinity_pred_value. If one
        does not, the honest answer is that nothing comparable came back --
        not a number in units this tool cannot vouch for.
        """
        patch_httpx(
            json_response(
                {
                    **one_structure(),
                    "affinities": {"L1": {"affinity_pic50": [10.59]}},
                }
            )
        )

        result = await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN, "id": "L1", "predict_affinity": True}],
            }
        )

        message = result.metadata["message"]
        assert "no affinity values" in message
        assert "10.59" not in message


@pytest.mark.asyncio
class TestSamplingTransparency:
    """Whether a single-sample pose is presented as provisional.

    diffusion_samples defaults to 1 for cost, which is defensible, but diffusion
    is stochastic: one sample is one draw. The confidence score does not convey
    that -- a lone sample can score 0.9 and still not reproduce -- so the
    response has to say it, or the pose gets read as settled fact.
    """

    async def test_a_single_sample_is_flagged_as_one_draw(self, tool, patch_httpx):
        patch_httpx(json_response(one_structure()))

        result = await tool.execute({"sequence": SEQUENCE})

        message = result.metadata["message"]
        assert "single draw" in message
        assert "stochastic" in message

    async def test_the_note_says_how_to_get_a_consensus(self, tool, patch_httpx):
        # A caveat the reader cannot act on is just hedging.
        patch_httpx(json_response(one_structure()))

        result = await tool.execute({"sequence": SEQUENCE})

        message = result.metadata["message"]
        assert "diffusion_samples=5" in message
        assert "plip_interactions" in message

    async def test_asking_for_several_samples_drops_the_note(self, tool, patch_httpx):
        patch_httpx(
            json_response(
                {
                    "structures": [
                        {"structure": _mmcif("a")},
                        {"structure": _mmcif("b")},
                    ],
                    "confidence_scores": [0.9, 0.8],
                }
            )
        )

        result = await tool.execute({"sequence": SEQUENCE, "diffusion_samples": 2})

        assert "single draw" not in result.metadata["message"]

    async def test_the_confidence_line_does_not_claim_a_best_of_one(
        self, tool, patch_httpx
    ):
        # "the best of the returned samples" is a strange thing to say about one
        # sample, and it implies a selection that did not happen.
        patch_httpx(json_response(one_structure(confidence=0.87)))

        result = await tool.execute({"sequence": SEQUENCE})

        message = result.metadata["message"]
        assert "Confidence: 0.870" in message
        assert "best of" not in message

    async def test_the_confidence_line_counts_the_samples_when_there_are_several(
        self, tool, patch_httpx
    ):
        patch_httpx(
            json_response(
                {
                    "structures": [
                        {"structure": _mmcif("a")},
                        {"structure": _mmcif("b")},
                        {"structure": _mmcif("c")},
                    ],
                    "confidence_scores": [0.5, 0.93, 0.7],
                }
            )
        )

        result = await tool.execute({"sequence": SEQUENCE, "diffusion_samples": 3})

        assert "best of 3 samples" in result.metadata["message"]

    async def test_the_schema_explains_when_to_raise_the_count(self, tool):
        described = tool.get_schema()["function"]["parameters"]["properties"]
        description = described["diffusion_samples"]["description"]
        assert "stochastic" in description
        assert "plip_interactions" in description

    async def test_affinity_sampling_still_defaults_above_one(self, tool):
        # The affinity head averages several samples already, which is why the
        # note above is about the pose rather than about the pIC50.
        from api.tools.boltz2 import DEFAULT_AFFINITY_DIFFUSION_SAMPLES

        assert DEFAULT_AFFINITY_DIFFUSION_SAMPLES > 3


@pytest.mark.asyncio
class TestAffinityIsReadAtGraderFidelity:
    """An affinity number is usually being compared against a threshold.

    Measured against a grader that co-folds the same molecule at ten diffusion
    samples and takes the mean, reads taken at three to five samples disagreed
    by up to 0.21 in binding probability and 0.30 in log10(IC50) -- against
    margins the agent had accepted at 0.02 and 0.08. The read has to be as
    stable as the decision resting on it.
    """

    def affinity_response(self, **fields):
        return json_response(
            {
                **one_structure(),
                "affinities": {"L1": {**fields}},
            }
        )

    def with_affinity(self, **extra):
        return {
            "sequence": SEQUENCE,
            "ligands": [{"smiles": ASPIRIN, "id": "L1", "predict_affinity": True}],
            **extra,
        }

    async def test_an_affinity_request_defaults_to_the_graders_sample_count(
        self, tool, patch_httpx
    ):
        from api.tools.boltz2 import DEFAULT_DIFFUSION_SAMPLES_FOR_AFFINITY

        handler = self.affinity_response(affinity_pred_value=[-1.2])
        patch_httpx(handler)

        await tool.execute(self.with_affinity())

        body = sent_body(handler)
        assert body["diffusion_samples"] == DEFAULT_DIFFUSION_SAMPLES_FOR_AFFINITY
        assert body["diffusion_samples_affinity"] == 10

    async def test_a_structure_only_request_still_costs_one_sample(
        self, tool, patch_httpx
    ):
        # The expensive default is for the call whose number gets compared, not
        # for "show me the complex".
        handler = json_response(one_structure())
        patch_httpx(handler)

        await tool.execute({"sequence": SEQUENCE, "ligands": [{"smiles": ASPIRIN}]})

        assert sent_body(handler)["diffusion_samples"] == 1

    async def test_an_explicit_sample_count_is_still_honoured(
        self, tool, patch_httpx
    ):
        handler = self.affinity_response(affinity_pred_value=[-1.2])
        patch_httpx(handler)

        await tool.execute(self.with_affinity(diffusion_samples=2))

        assert sent_body(handler)["diffusion_samples"] == 2

    async def test_a_thin_read_says_what_it_cannot_settle(self, tool, patch_httpx):
        patch_httpx(self.affinity_response(affinity_pred_value=[-1.2]))

        result = await tool.execute(self.with_affinity(diffusion_samples=3))

        message = result.metadata["message"]
        assert "Read from 3 structure sample(s)" in message
        assert "0.30 in log10(IC50)" in message
        assert "undecided" in message

    async def test_a_full_read_is_not_hedged(self, tool, patch_httpx):
        patch_httpx(self.affinity_response(affinity_pred_value=[-1.2]))

        result = await tool.execute(self.with_affinity())

        assert "undecided" not in result.metadata["message"]

    async def test_several_draws_are_averaged_not_sampled(self, tool, patch_httpx):
        # Element zero belongs to the highest-confidence structure, so taking it
        # is both a different statistic from the grader's and a rosier one.
        patch_httpx(
            self.affinity_response(
                affinity_pred_value=[-2.0, -1.0, -1.5],
                affinity_probability_binary=[0.9, 0.7, 0.8],
            )
        )

        result = await tool.execute(self.with_affinity())

        assert result.metadata["affinity_log_ic50_um"] == pytest.approx(-1.5)
        assert result.metadata["affinity_binding_probability"] == pytest.approx(0.8)

    async def test_the_spread_across_draws_is_reported(self, tool, patch_httpx):
        patch_httpx(
            self.affinity_response(affinity_pred_value=[-2.0, -1.0, -1.5])
        )

        result = await tool.execute(self.with_affinity())

        message = result.metadata["message"]
        assert "Averaged over 3 affinity draws" in message
        assert "spread 1.000" in message

    async def test_a_single_draw_needs_no_averaging_note(self, tool, patch_httpx):
        patch_httpx(self.affinity_response(affinity_pred_value=[-1.2]))

        result = await tool.execute(self.with_affinity())

        assert "Averaged over" not in result.metadata["message"]

    async def test_a_single_ensemble_value_says_it_has_no_spread(
        self, tool, patch_httpx
    ):
        # The hosted service returns one number per field with no per-sample
        # breakdown, so there is no spread to quote -- and saying nothing reads
        # as a stable read. On smdd_004_Cathepsin_K_0 the agent accepted 0.71
        # against a 0.70 gate as the one candidate of seven that cleared it,
        # and the grader's read of that molecule was 0.6957.
        patch_httpx(
            self.affinity_response(
                affinity_pred_value=[-1.2], affinity_probability_binary=[0.71]
            )
        )

        result = await tool.execute(self.with_affinity())

        message = result.metadata["message"]
        assert "one ensemble value, not a mean over draws" in message
        assert "is not a margin" in message

    async def test_a_spread_replaces_the_no_spread_note(self, tool, patch_httpx):
        # When draws are available the spread itself is the better statement,
        # and both lines at once would be contradictory.
        patch_httpx(
            self.affinity_response(affinity_pred_value=[-2.0, -1.0, -1.5])
        )

        result = await tool.execute(self.with_affinity())

        message = result.metadata["message"]
        assert "Averaged over 3 affinity draws" in message
        assert "one ensemble value" not in message

    async def test_affinity_prints_three_decimals(self, tool, patch_httpx):
        # Two decimals cannot express the difference between clearing a 0.3
        # tolerance and missing it.
        patch_httpx(self.affinity_response(affinity_pred_value=[-1.2345]))

        result = await tool.execute(self.with_affinity())

        assert "log10(IC50 in uM): -1.234" in result.metadata["message"]


@pytest.mark.asyncio
class TestFoldingFromAStoredStructure:
    """Handing over the complex instead of re-deriving its FASTA.

    Nearly every measured lead-optimisation run spent three to seven sandbox
    calls extracting the sequence from the task's complex.pdb, hitting
    `ImportError: cannot import name 'three_to_one'` and biotite attribute
    errors on the way; one produced a chain whose printed length was 125
    residues out and lost two oracle calls to the resulting pocket mismatch.
    """

    COMPLEX = (
        "ATOM      1  N   MET A   1      11.1   6.1  -6.5  1.00  0.00           N\n"
        "ATOM      2  CA  MET A   1      11.6   6.0  -5.1  1.00  0.00           C\n"
        "ATOM      3  N   GLY A   2      13.6   6.9  -4.1  1.00  0.00           N\n"
        "ATOM      4  CA  GLY A   2      15.0   7.2  -4.0  1.00  0.00           C\n"
        "ATOM      5  CA  SER B   1      20.0   7.2  -4.0  1.00  0.00           C\n"
        "HETATM    6  C1  LIG L   1      25.0   7.2  -4.0  1.00  0.00           C\n"
        "END\n"
    )

    async def test_each_chain_is_folded_with_its_own_sequence(
        self, tool, storage, patch_httpx
    ):
        handler = json_response(one_structure())
        patch_httpx(handler)
        ref = await storage.store(data_type="pdb", content=self.COMPLEX.encode())

        await tool.execute({"structure_ref": ref})

        polymers = sent_body(handler)["polymers"]
        assert [(p["id"], p["sequence"]) for p in polymers] == [
            ("A", "MG"),
            ("B", "S"),
        ]

    async def test_the_ligand_records_are_not_read_as_a_chain(
        self, tool, storage, patch_httpx
    ):
        # HETATM is a ligand or an additive, not part of the protein.
        handler = json_response(one_structure())
        patch_httpx(handler)
        ref = await storage.store(data_type="pdb", content=self.COMPLEX.encode())

        await tool.execute({"structure_ref": ref})

        assert {p["id"] for p in sent_body(handler)["polymers"]} == {"A", "B"}

    async def test_explicit_polymers_still_win(self, tool, storage, patch_httpx):
        handler = json_response(one_structure())
        patch_httpx(handler)
        ref = await storage.store(data_type="pdb", content=self.COMPLEX.encode())

        await tool.execute(
            {
                "structure_ref": ref,
                "polymers": [{"molecule_type": "protein", "sequence": SEQUENCE}],
            }
        )

        assert sent_body(handler)["polymers"][0]["sequence"] == SEQUENCE

    async def test_a_structure_with_no_protein_says_so(
        self, tool, storage, patch_httpx
    ):
        patch_httpx(json_response(one_structure()))
        ref = await storage.store(
            data_type="pdb",
            content=b"HETATM    1  C1  LIG L   1      25.0 7.2 -4.0\nEND\n",
        )

        result = await tool.execute({"structure_ref": ref})

        assert result.content_type is ContentType.ERROR
        assert "No protein chains" in result.data

    async def test_an_unknown_reference_is_a_clear_error(self, tool, patch_httpx):
        patch_httpx(json_response(one_structure()))

        result = await tool.execute({"structure_ref": "pdb_deadbeef"})

        assert result.content_type is ContentType.ERROR

    async def test_the_error_without_any_input_names_the_structure_route(
        self, tool, patch_httpx
    ):
        patch_httpx(json_response(one_structure()))

        result = await tool.execute({})

        assert "structure_ref" in result.data


class TestSequenceExtraction:
    def test_a_residue_is_counted_once_however_many_atoms_it_has(self):
        pdb = "".join(
            f"ATOM  {index:>5}  C{index}  ALA A   1      1.0 1.0 1.0\n"
            for index in range(1, 6)
        )
        assert Boltz2Tool._sequences_from_pdb(pdb) == {"A": "A"}

    def test_insertion_codes_are_separate_residues(self):
        pdb = (
            "ATOM      1  CA  ALA A  52      1.0 1.0 1.0\n"
            "ATOM      2  CA  GLY A  52A     1.0 1.0 1.0\n"
        )
        assert Boltz2Tool._sequences_from_pdb(pdb) == {"A": "AG"}

    def test_selenomethionine_reads_as_methionine(self):
        pdb = "ATOM      1  CA  MSE A   1      1.0 1.0 1.0\n"
        assert Boltz2Tool._sequences_from_pdb(pdb) == {"A": "M"}

    def test_an_unknown_residue_holds_its_position(self):
        # Dropping it would shift every residue number after it, which is what
        # makes a pocket constraint address the wrong side chain.
        pdb = (
            "ATOM      1  CA  ALA A   1      1.0 1.0 1.0\n"
            "ATOM      2  CA  UNK A   2      1.0 1.0 1.0\n"
            "ATOM      3  CA  GLY A   3      1.0 1.0 1.0\n"
        )
        assert Boltz2Tool._sequences_from_pdb(pdb) == {"A": "AXG"}

    def test_a_blank_chain_id_becomes_a(self):
        pdb = "ATOM      1  CA  ALA     1      1.0 1.0 1.0\n"
        assert Boltz2Tool._sequences_from_pdb(pdb) == {"A": "A"}

    def test_a_file_with_no_atom_records_is_empty(self):
        assert Boltz2Tool._sequences_from_pdb("REMARK nothing here\nEND\n") == {}


@pytest.mark.asyncio
class TestTheCalibrationNote:
    """Spending one call on a molecule whose answer is already known.

    The brief states the reference's affinity, so folding the reference
    measures the offset between the agent's pipeline and the one that will
    score it. Exactly one of twenty-three lost tasks did this, and it was the
    only run whose numbers agreed with the grader's.
    """

    def affinity_call(self):
        return {
            "sequence": SEQUENCE,
            "ligands": [{"smiles": ASPIRIN, "id": "L1", "predict_affinity": True}],
        }

    @pytest.fixture
    def spent(self, monkeypatch):
        def configure(used: int | None):
            async def fake_state(_session_id, _tool_name):
                if used is None:
                    return None
                return budget.Verdict(
                    allowed=True,
                    state=budget.BudgetState(
                        tool_name="boltz2", limit=8, used=used
                    ),
                )

            monkeypatch.setattr(budget, "current_state", fake_state)

        return configure

    async def test_the_first_call_suggests_folding_the_reference(
        self, tool, patch_httpx, spent
    ):
        spent(1)
        patch_httpx(
            json_response(
                {
                    **one_structure(),
                    "affinities": {"L1": {"affinity_pred_value": [-1.2]}},
                }
            )
        )

        result = await tool.execute(self.affinity_call())

        message = result.metadata["message"]
        assert "first affinity call of this session" in message
        assert "different pipelines" in message

    async def test_later_calls_are_not_reminded(self, tool, patch_httpx, spent):
        spent(4)
        patch_httpx(
            json_response(
                {
                    **one_structure(),
                    "affinities": {"L1": {"affinity_pred_value": [-1.2]}},
                }
            )
        )

        result = await tool.execute(self.affinity_call())

        assert "first affinity call" not in result.metadata["message"]

    async def test_an_unbudgeted_session_is_not_reminded_every_call(
        self, tool, patch_httpx, spent
    ):
        # Without a counter there is no way to tell a first call from a tenth,
        # and a note on every call is noise.
        spent(None)
        patch_httpx(
            json_response(
                {
                    **one_structure(),
                    "affinities": {"L1": {"affinity_pred_value": [-1.2]}},
                }
            )
        )

        result = await tool.execute(self.affinity_call())

        assert "first affinity call" not in result.metadata["message"]

    async def test_a_structure_only_call_is_not_reminded(
        self, tool, patch_httpx, spent
    ):
        spent(1)
        patch_httpx(json_response(one_structure()))

        result = await tool.execute({"sequence": SEQUENCE})

        assert "first affinity call" not in result.metadata["message"]


class TestConsensusArithmetic:
    def test_a_one_element_list_is_unchanged(self):
        assert Boltz2Tool._consensus([-0.4]) == (-0.4, 1, 0.0)

    def test_a_bare_number_is_accepted(self):
        assert Boltz2Tool._consensus(0.82) == (0.82, 1, 0.0)

    def test_several_numbers_average(self):
        mean, count, spread = Boltz2Tool._consensus([0.9, 0.7, 0.8])
        assert mean == pytest.approx(0.8)
        assert count == 3
        assert spread == pytest.approx(0.2)

    def test_non_numbers_are_skipped(self):
        assert Boltz2Tool._consensus([None, "x", 1.0]) == (1.0, 1, 0.0)

    def test_nothing_numeric_is_none(self):
        assert Boltz2Tool._consensus([]) is None
        assert Boltz2Tool._consensus(["x"]) is None
        assert Boltz2Tool._consensus(None) is None

    def test_booleans_are_not_numbers(self):
        assert Boltz2Tool._consensus([True, False]) is None


@pytest.mark.asyncio
class TestFailures:
    async def test_a_422_surfaces_the_endpoint_complaint(self, tool, patch_httpx):
        patch_httpx(
            json_response(
                {"error": "polymers.0.sequence: invalid residue at position 4"},
                status=422,
            )
        )

        result = await tool.execute({"sequence": SEQUENCE})

        assert result.content_type == ContentType.ERROR
        assert "invalid residue at position 4" in result.data
        assert "422" in result.data

    async def test_a_queued_job_is_reported_rather_than_parsed(
        self, tool, patch_httpx
    ):
        patch_httpx(json_response({"id": "job-1"}, status=202))

        result = await tool.execute({"sequence": SEQUENCE})

        assert result.content_type == ContentType.ERROR
        assert "queued" in result.data

    async def test_an_empty_structures_list_is_an_error(self, tool, patch_httpx):
        patch_httpx(json_response({"structures": [], "confidence_scores": []}))

        result = await tool.execute({"sequence": SEQUENCE})

        assert result.content_type == ContentType.ERROR
        assert "no structures" in result.data

    async def test_structures_without_coordinates_are_an_error(
        self, tool, patch_httpx
    ):
        patch_httpx(
            json_response({"structures": [{"format": "mmcif", "structure": ""}]})
        )

        result = await tool.execute({"sequence": SEQUENCE})

        assert result.content_type == ContentType.ERROR
        assert "no coordinate data" in result.data


class TestSchema:
    def test_output_format_is_not_offered_as_a_parameter(self):
        properties = Boltz2Tool().get_schema()["function"]["parameters"][
            "properties"
        ]
        assert "output_format" not in properties

    def test_the_schema_points_at_the_bound_skill(self):
        description = Boltz2Tool().get_schema()["function"]["description"]
        assert 'load_skill(skill_id="boltz2-nim")' in description

    def test_the_description_distinguishes_the_three_affinity_routes(self):
        description = Boltz2Tool().get_schema()["function"]["description"]
        assert "openfold3" in description
        assert "vina_dock" in description

    def test_reference_parameters_are_annotated_for_the_ref_resolver(self):
        properties = Boltz2Tool().get_schema()["function"]["parameters"][
            "properties"
        ]
        assert properties["msa_ref"]["x-aevom-reference"]["data_type"] == "msa"
        assert (
            properties["sequence_ref"]["x-aevom-reference"]["data_type"]
            == "sequence"
        )


def flaky_server(statuses, payload, headers=None):
    """Answer with each status in turn, then ``payload``; count the requests."""
    queue = list(statuses)

    def handler(request: httpx.Request) -> httpx.Response:
        handler.calls += 1
        if queue:
            return httpx.Response(queue.pop(0), json={"status": 429, "title": "Too Many Requests"}, headers=headers or {})
        return httpx.Response(200, json=payload)

    handler.calls = 0
    return handler


@pytest.fixture
def recorded_waits(monkeypatch):
    waits = []

    async def record(seconds):
        waits.append(seconds)

    monkeypatch.setattr("api.retry._sleep", record)
    return waits


@pytest.mark.asyncio
class TestRateLimits:
    """A 429 is the gateway refusing before any work, not the fold failing.

    Surfaced to the model it read as a broken tool and cost a call of the
    strict profile's eight-call budget; past benchmark runs logged about a
    thousand of them.
    """

    async def test_a_rate_limited_fold_is_retried_until_it_runs(self, tool, patch_httpx, recorded_waits):
        server = flaky_server([429, 429, 503], one_structure())
        patch_httpx(server)

        result = await tool.execute({"sequence": SEQUENCE})

        assert result.content_type == ContentType.DATA_REFERENCE
        assert server.calls == 4
        for wait, nominal in zip(recorded_waits, (5, 10, 20), strict=True):
            assert nominal / 2 <= wait <= nominal

    async def test_retry_after_is_honoured(self, tool, patch_httpx, recorded_waits):
        patch_httpx(flaky_server([429], one_structure(), headers={"Retry-After": "40"}))

        await tool.execute({"sequence": SEQUENCE})

        assert recorded_waits == [40.0]

    async def test_a_rejected_request_is_not_retried(self, tool, patch_httpx, recorded_waits):
        server = flaky_server([422], one_structure())
        patch_httpx(server)

        result = await tool.execute({"sequence": SEQUENCE})

        assert result.content_type == ContentType.ERROR
        assert server.calls == 1 and recorded_waits == []

    async def test_giving_up_says_how_long_it_tried(self, tool, patch_httpx, monkeypatch):
        monkeypatch.setenv("AEVOM_API_MAX_RETRIES", "2")
        server = flaky_server([429, 429, 429], one_structure())
        patch_httpx(server)

        result = await tool.execute({"sequence": SEQUENCE})

        assert result.content_type == ContentType.ERROR
        assert "HTTP 429" in result.data and "Still refused after 3 attempts" in result.data
        assert server.calls == 3


@pytest.mark.asyncio
class TestSmilesNoConstraintWorkaround:
    """Hosted Boltz-2 NIM drops or truncates SMILES ligands when neither
    ``predict_affinity`` nor ``constraints`` is sent, because those requests
    route to the BioNeMo Inference Runtime backend.
    """

    async def test_smiles_without_constraints_sets_predict_affinity(
        self, tool, patch_httpx
    ):
        handler = json_response(one_structure())
        patch_httpx(handler)

        result = await tool.execute(
            {"sequence": SEQUENCE, "ligands": [{"smiles": ASPIRIN}]}
        )

        body = sent_body(handler)
        assert body["ligands"][0]["predict_affinity"] is True
        assert body["diffusion_samples"] == 1
        assert "sampling_steps_affinity" not in body
        assert "diffusion_samples_affinity" not in body
        assert "Affinity was requested" not in result.metadata["message"]
        assert "pocket" not in result.metadata["message"].lower()

    async def test_smiles_with_explicit_false_still_applies_workaround(
        self, tool, patch_httpx
    ):
        handler = json_response(one_structure())
        patch_httpx(handler)

        await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN, "predict_affinity": False}],
            }
        )

        assert sent_body(handler)["ligands"][0]["predict_affinity"] is True

    async def test_smiles_with_pocket_shorthand_does_not_force_predict_affinity(
        self, tool, patch_httpx
    ):
        handler = json_response(one_structure())
        patch_httpx(handler)

        await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN}],
                "pocket": "A:3, A:5",
            }
        )

        assert "predict_affinity" not in sent_body(handler)["ligands"][0]

    async def test_smiles_with_explicit_constraint_does_not_force_predict_affinity(
        self, tool, patch_httpx
    ):
        handler = json_response(one_structure())
        patch_httpx(handler)

        await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": [{"smiles": ASPIRIN, "id": "L1"}],
                "constraints": [
                    {
                        "constraint_type": "pocket",
                        "binder": "L1",
                        "contacts": [{"id": "A", "residue_index": 3}],
                    }
                ],
            }
        )

        assert "predict_affinity" not in sent_body(handler)["ligands"][0]

    async def test_ccd_only_without_constraints_does_not_force_predict_affinity(
        self, tool, patch_httpx
    ):
        handler = json_response(one_structure())
        patch_httpx(handler)

        await tool.execute({"sequence": SEQUENCE, "ligands": [{"ccd": "ATP"}]})

        assert "predict_affinity" not in sent_body(handler)["ligands"][0]

    async def test_multiple_ligands_sets_predict_affinity_on_only_first_smiles(
        self, tool, patch_httpx
    ):
        handler = json_response(one_structure())
        patch_httpx(handler)

        await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": [
                    {"ccd": "ATP"},
                    {"smiles": ASPIRIN},
                    {"smiles": "CCO"},
                ],
            }
        )

        ligands = sent_body(handler)["ligands"]
        assert "predict_affinity" not in ligands[0]
        assert ligands[1]["predict_affinity"] is True
        assert "predict_affinity" not in ligands[2]

    async def test_existing_predict_affinity_on_ccd_prevents_second_flag_on_smiles(
        self, tool, patch_httpx
    ):
        handler = json_response(with_affinity())
        patch_httpx(handler)

        await tool.execute(
            {
                "sequence": SEQUENCE,
                "ligands": [
                    {"ccd": "ATP", "id": "L1", "predict_affinity": True},
                    {"smiles": ASPIRIN, "id": "L2"},
                ],
            }
        )

        ligands = sent_body(handler)["ligands"]
        assert ligands[0]["predict_affinity"] is True
        assert "predict_affinity" not in ligands[1]

    async def test_workaround_does_not_report_unsolicited_affinity(
        self, tool, patch_httpx
    ):
        patch_httpx(json_response(with_affinity()))

        result = await tool.execute(
            {"sequence": SEQUENCE, "ligands": [{"smiles": ASPIRIN, "id": "L1"}]}
        )

        assert "Predicted affinity" not in result.metadata["message"]
        assert result.metadata["affinity_ligand_id"] == ""
