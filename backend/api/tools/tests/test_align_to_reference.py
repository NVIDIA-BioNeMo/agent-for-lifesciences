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

"""Tests for the align_to_reference tool.

The superposition itself is the plip suite's business and is stubbed throughout.
What matters here is what the tool does with the answer: that the overlay is
shown without being asked for, that the two ligands are coloured apart when it
is, and that each displacement is turned into a statement about which edit it
calls for rather than left as a number.

That last one is the whole reason the tool exists. A list of missing contacts
says which residues are unengaged; it cannot distinguish a group two angstroms
short of one -- fix the linker -- from a scaffold that never reaches that part
of the pocket at all. Those are opposite changes.
"""

import pytest

from api.storage import DataStorageService, InMemoryDataArtifactRepository
from api.tools.align_to_reference import (
    CANDIDATE_LIGAND_CHAIN,
    REFERENCE_LIGAND_CHAIN,
    AlignToReferenceTool,
)
from api.tools.base import ContentType

OVERLAY = (
    "ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00  0.00           C\n"
    "ATOM      2  CA  ALA B   2      12.000  10.000  10.000  1.00  0.00           C\n"
    "TER\n"
    "HETATM    3  C1  LIG R   1       0.000   0.000   0.000  1.00  0.00           C\n"
    "TER\n"
    "HETATM    4  C1  UNL L   1       1.000   0.000   0.000  1.00  0.00           C\n"
    "TER\nEND\n"
)


def displacement(
    key: str, distance: float | None, verdict: str, atom: str = "C1"
) -> dict:
    """One displacement row as the service would report it."""
    return {
        "key": key,
        "reference_point": [1.0, 2.0, 3.0],
        "distance": distance,
        "nearest_atom": atom,
        "nearest_element": "C",
        "verdict": verdict,
    }


def response(displacements: list[dict] | None = None, **overrides) -> dict:
    """One /align response."""
    displacements = displacements or []
    payload = {
        "success": True,
        "rmsd": 0.42,
        "matched_residues": 61,
        "overlay_pdb": OVERLAY,
        "centroid_shift": 1.8,
        "reference_ligand": "LIG:L:1",
        "candidate_ligand": "UNL:L:1",
        "reference_ligand_chain": REFERENCE_LIGAND_CHAIN,
        "candidate_ligand_chain": CANDIDATE_LIGAND_CHAIN,
        "displacements": displacements,
        "num_reached": sum(1 for d in displacements if d["verdict"] == "reached"),
        "num_near": sum(1 for d in displacements if d["verdict"] == "near"),
        "num_far": sum(1 for d in displacements if d["verdict"] == "far"),
        "warnings": [],
    }
    payload.update(overrides)
    return payload


@pytest.fixture
def storage():
    return DataStorageService(repository=InMemoryDataArtifactRepository())


@pytest.fixture
def tool(storage):
    instance = AlignToReferenceTool()
    instance._storage = storage
    return instance


def stub(tool, payload, calls: list | None = None):
    """Replace the tool's service call with a canned response."""

    async def _call(endpoint, method="POST", json_data=None, timeout=30.0, retries=0):
        if calls is not None:
            calls.append(json_data)
        if isinstance(payload, Exception):
            raise payload
        return payload

    tool._call_service = _call


async def complex_ref(storage, name: str = "complex") -> str:
    return await storage.store(
        "pdb", b"ATOM      1  N   ALA A   1\nEND\n", description=name
    )


async def both(storage) -> tuple[str, str]:
    return (
        await complex_ref(storage, "candidate"),
        await complex_ref(storage, "reference"),
    )


class TestInputHandling:
    @pytest.mark.asyncio
    async def test_requires_a_candidate(self, tool, storage):
        reference = await complex_ref(storage)
        result = await tool.execute({"reference_ref": reference})
        assert result.content_type == ContentType.ERROR
        assert "candidate_ref" in result.data

    @pytest.mark.asyncio
    async def test_requires_a_reference(self, tool, storage):
        candidate = await complex_ref(storage)
        result = await tool.execute({"candidate_ref": candidate})
        assert result.content_type == ContentType.ERROR
        assert "reference_ref" in result.data

    @pytest.mark.asyncio
    async def test_a_bad_reference_names_where_one_comes_from(self, tool, storage):
        candidate = await complex_ref(storage)
        result = await tool.execute(
            {"candidate_ref": candidate, "reference_ref": "not-a-ref"}
        )
        assert result.content_type == ContentType.ERROR
        assert "boltz2_predict" in result.data

    @pytest.mark.asyncio
    async def test_a_missing_artifact_says_it_may_have_expired(self, tool, storage):
        candidate = await complex_ref(storage)
        result = await tool.execute(
            {"candidate_ref": candidate, "reference_ref": "pdb_deadbeef"}
        )
        assert result.content_type == ContentType.ERROR
        assert "expired" in result.data

    @pytest.mark.asyncio
    async def test_contact_points_must_be_a_mapping(self, tool, storage):
        candidate, reference = await both(storage)
        stub(tool, response())
        result = await tool.execute(
            {
                "candidate_ref": candidate,
                "reference_ref": reference,
                "contact_points": ["A:84:hbond"],
            }
        )
        assert result.content_type == ContentType.ERROR
        assert "contact_points" in result.data

    @pytest.mark.asyncio
    async def test_passes_the_arguments_through(self, tool, storage):
        candidate, reference = await both(storage)
        calls: list = []
        stub(tool, response(), calls)
        await tool.execute(
            {
                "candidate_ref": candidate,
                "reference_ref": reference,
                "contact_points": {"A:84:hbond": [1.0, 2.0, 3.0]},
                "candidate_ligand": "UNL",
                "pocket_radius": 12.0,
            }
        )
        (payload,) = calls
        assert payload["contact_points"] == {"A:84:hbond": [1.0, 2.0, 3.0]}
        assert payload["candidate_ligand"] == "UNL"
        assert payload["pocket_radius"] == 12.0
        assert "reference_ligand" not in payload

    @pytest.mark.asyncio
    async def test_a_service_error_is_reported(self, tool, storage):
        candidate, reference = await both(storage)
        stub(tool, {"success": False, "error": "Only 3 pocket residue(s) shared"})
        result = await tool.execute(
            {"candidate_ref": candidate, "reference_ref": reference}
        )
        assert result.content_type == ContentType.ERROR
        assert "3 pocket residue" in result.data


class TestTheOverlayIsShownWithoutAsking:
    """A placement problem needs a picture, and a flag means it gets skipped.

    There is no `show` parameter on purpose: the overlay is the one artifact
    that makes two ligands in one pocket legible, and it is needed exactly when
    a run is going badly and nobody thinks to ask for it.
    """

    @pytest.mark.asyncio
    async def test_the_overlay_is_emitted_as_a_visualization(self, tool, storage):
        candidate, reference = await both(storage)
        stub(tool, response())
        result = await tool.execute(
            {"candidate_ref": candidate, "reference_ref": reference}
        )
        (event,) = result.metadata["visualization_events"]
        assert event["type"] == "visualize_pdb"
        assert event["format"] == "pdb"
        assert event["pdb"] == OVERLAY

    @pytest.mark.asyncio
    async def test_the_two_ligands_are_coloured_apart(self, tool, storage):
        # Without roles the overlay renders in one colour, which is the one
        # thing it exists not to do.
        candidate, reference = await both(storage)
        stub(tool, response())
        result = await tool.execute(
            {"candidate_ref": candidate, "reference_ref": reference}
        )
        (event,) = result.metadata["visualization_events"]
        assert event["roles"]["binder"] == [CANDIDATE_LIGAND_CHAIN]
        assert REFERENCE_LIGAND_CHAIN in event["roles"]["target"]
        assert CANDIDATE_LIGAND_CHAIN not in event["roles"]["target"]

    @pytest.mark.asyncio
    async def test_every_receptor_chain_is_a_target(self, tool, storage):
        candidate, reference = await both(storage)
        stub(tool, response())
        result = await tool.execute(
            {"candidate_ref": candidate, "reference_ref": reference}
        )
        (event,) = result.metadata["visualization_events"]
        assert {"A", "B"} <= set(event["roles"]["target"])

    @pytest.mark.asyncio
    async def test_the_overlay_is_also_stored_for_reprofiling(self, tool, storage):
        # The point of storing it is that PLIP can be pointed back at either
        # ligand by chain, which is how a candidate gets re-scored in the
        # reference's own frame.
        candidate, reference = await both(storage)
        stub(tool, response())
        result = await tool.execute(
            {"candidate_ref": candidate, "reference_ref": reference}
        )
        assert result.content_type == ContentType.DATA_REFERENCE
        assert (await storage.retrieve(result.data)).decode() == OVERLAY
        assert REFERENCE_LIGAND_CHAIN in result.metadata["message"]


class TestRendering:
    @pytest.mark.asyncio
    async def test_leads_with_the_quality_of_the_superposition(self, tool, storage):
        # Every displacement is measured in the fitted frame, so how well the
        # frame fitted comes before anything measured in it.
        candidate, reference = await both(storage)
        stub(tool, response())
        result = await tool.execute(
            {"candidate_ref": candidate, "reference_ref": reference}
        )
        assert "61 shared pocket residue" in result.metadata["message"]
        assert "0.42 A RMSD" in result.metadata["message"]
        assert "1.80 A" in result.metadata["message"]

    @pytest.mark.asyncio
    async def test_a_poor_superposition_carries_its_warning(self, tool, storage):
        candidate, reference = await both(storage)
        stub(
            tool,
            response(warnings=["The pocket superposed to only 3.10 A RMSD"]),
        )
        result = await tool.execute(
            {"candidate_ref": candidate, "reference_ref": reference}
        )
        assert "3.10 A RMSD" in result.metadata["message"]

    @pytest.mark.asyncio
    async def test_each_displacement_is_a_row(self, tool, storage):
        candidate, reference = await both(storage)
        stub(
            tool,
            response(
                [
                    displacement("A:84:hbond", 0.4, "reached"),
                    displacement("A:90:hydrophobic", 2.6, "near"),
                ]
            ),
        )
        result = await tool.execute(
            {"candidate_ref": candidate, "reference_ref": reference}
        )
        message = result.metadata["message"]
        assert "A:84:hbond" in message
        assert "0.40 A" in message
        assert "A:90:hydrophobic" in message
        assert "2.60 A" in message

    @pytest.mark.asyncio
    async def test_no_contact_points_says_how_to_get_them(self, tool, storage):
        candidate, reference = await both(storage)
        stub(tool, response())
        result = await tool.execute(
            {"candidate_ref": candidate, "reference_ref": reference}
        )
        assert "plip_interactions" in result.metadata["message"]

    @pytest.mark.asyncio
    async def test_the_numbers_reach_the_metadata(self, tool, storage):
        # The findings ledger needs the scalars, not a re-parse of the prose.
        candidate, reference = await both(storage)
        stub(tool, response([displacement("A:84:hbond", 0.4, "reached")]))
        result = await tool.execute(
            {"candidate_ref": candidate, "reference_ref": reference}
        )
        assert result.metadata["rmsd"] == 0.42
        assert result.metadata["matched_residues"] == 61
        assert result.metadata["centroid_shift"] == 1.8
        assert len(result.metadata["displacements"]) == 1


class TestTheAdviceNamesTheEdit:
    """Which change a displacement calls for, which is why it is measured.

    Naming it is the point. Without this the output is a column of distances
    and the next edit is still a guess -- which is how a run ends up doing
    text surgery on a SMILES string and hoping.
    """

    @pytest.mark.asyncio
    async def test_a_near_miss_is_a_length_change(self, tool, storage):
        candidate, reference = await both(storage)
        stub(tool, response([displacement("A:90:hydrophobic", 2.6, "near")]))
        result = await tool.execute(
            {"candidate_ref": candidate, "reference_ref": reference}
        )
        message = result.metadata["message"]
        assert "not a new scaffold" in message
        assert "A:90:hydrophobic" in message

    @pytest.mark.asyncio
    async def test_a_far_miss_is_a_scaffold_change(self, tool, storage):
        candidate, reference = await both(storage)
        stub(tool, response([displacement("A:200:aromatic", 7.8, "far")]))
        result = await tool.execute(
            {"candidate_ref": candidate, "reference_ref": reference}
        )
        message = result.metadata["message"]
        assert "what the scaffold spans" in message
        assert "no re-posing" in message

    @pytest.mark.asyncio
    async def test_all_reached_points_at_chemistry_not_geometry(self, tool, storage):
        # The interesting case: the atoms are in the right places. If the score
        # is still low the problem is which atoms they are, and moving anything
        # makes it worse.
        candidate, reference = await both(storage)
        stub(
            tool,
            response(
                [
                    displacement("A:84:hbond", 0.4, "reached"),
                    displacement("A:90:hydrophobic", 1.1, "reached"),
                ]
            ),
        )
        result = await tool.execute(
            {"candidate_ref": candidate, "reference_ref": reference}
        )
        message = result.metadata["message"]
        assert "right places and the wrong kinds" in message
        assert "rather than moving anything" in message


class TestSchema:
    def test_requires_both_structures(self):
        parameters = AlignToReferenceTool().get_schema()["function"]["parameters"]
        assert set(parameters["required"]) == {"candidate_ref", "reference_ref"}

    def test_both_structure_arguments_are_declared_references(self):
        # Without the marker the context layer cannot tell a reference from a
        # literal, and the argument gets inlined into the prompt.
        properties = AlignToReferenceTool().get_schema()["function"]["parameters"][
            "properties"
        ]
        for name in ("candidate_ref", "reference_ref"):
            assert properties[name]["x-aevom-reference"]["data_type"] == "pdb"

    def test_the_description_says_why_inspection_will_not_do(self):
        description = AlignToReferenceTool().get_schema()["function"]["description"]
        assert "do not" in description and "coordinate frame" in description
