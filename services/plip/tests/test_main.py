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

"""Tests for the PLIP service HTTP surface.

The behaviour worth pinning is partial failure. A request carries an ensemble,
and one unreadable diffusion sample out of ten must not discard the other nine --
so a bad structure lands in `failed` while the rest are profiled and folded.
"""

import pathlib

import pytest
from fastapi.testclient import TestClient

from app.main import MAX_STRUCTURES, app

FIXTURE = pathlib.Path(__file__).parent / "1eve_site.pdb"
DONEPEZIL = "E20:A:2001"


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module")
def structure() -> str:
    return FIXTURE.read_text()


def post(client, **payload):
    response = client.post("/interactions", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


class TestService:
    def test_health(self, client):
        body = client.get("/health").json()
        assert body["status"] == "healthy"
        assert body["service"] == "plip"

    def test_publishes_the_families_it_detects(self, client):
        body = client.get("/families").json()
        names = [entry["name"] for entry in body["families"]]
        assert "pistacking" in names
        assert len(names) == 8
        assert body["max_structures"] == MAX_STRUCTURES


class TestSingleStructure:
    def test_profiles_one_structure(self, client, structure):
        body = post(client, structures=[{"name": "pose", "content": structure}])
        assert body["success"]
        assert body["structures"][0]["designated"] == DONEPEZIL
        assert len(body["structures"][0]["fingerprint"]) == 9

    def test_a_single_structure_folds_to_full_consensus(self, client, structure):
        body = post(client, structures=[{"name": "pose", "content": structure}])
        assert body["consensus"]["total_structures"] == 1
        assert len(body["consensus"]["conserved"]) == 9
        assert body["consensus"]["num_variable"] == 0

    def test_reports_consensus_residues(self, client, structure):
        body = post(client, structures=[{"name": "pose", "content": structure}])
        residues = body["consensus_residues"]
        assert {entry["residue_number"] for entry in residues} == {
            84,
            121,
            279,
            288,
            330,
            331,
            334,
        }

    def test_carries_the_family_legend(self, client, structure):
        body = post(client, structures=[{"name": "pose", "content": structure}])
        assert body["families"]["pistacking"] == "pi-stacking"


class TestEnsemble:
    def test_identical_poses_are_fully_conserved(self, client, structure):
        body = post(
            client,
            structures=[
                {"name": f"pose{index}", "content": structure} for index in range(3)
            ],
        )
        assert body["consensus"]["total_structures"] == 3
        assert all(
            entry["fraction"] == 1.0 for entry in body["consensus"]["conserved"]
        )

    def test_the_threshold_is_honoured(self, client, structure):
        protein_only = "\n".join(
            line
            for line in structure.splitlines()
            if not line.startswith(("HETATM", "CONECT", "HET   ", "LINK  "))
        )
        # One pose binds, one does not: every interaction sits at exactly half.
        body = post(
            client,
            structures=[
                {"name": "bound", "content": structure},
                {"name": "empty", "content": protein_only},
            ],
            consensus_threshold=0.9,
        )
        assert body["consensus"]["conserved"] == []
        assert body["consensus"]["num_variable"] == 9


class TestPartialFailure:
    def test_one_bad_structure_does_not_discard_the_others(self, client, structure):
        body = post(
            client,
            structures=[
                {"name": "good", "content": structure},
                {"name": "bad", "content": "not a structure at all"},
            ],
        )
        assert body["success"]
        assert [entry["name"] for entry in body["structures"]] == ["good"]
        assert [entry["name"] for entry in body["failed"]] == ["bad"]
        # The denominator is the structures that were profiled, not the ones
        # that were sent -- otherwise a parse failure looks like a pose that
        # simply did not make the interaction.
        assert body["consensus"]["total_structures"] == 1

    def test_all_bad_is_a_failed_request(self, client):
        body = post(client, structures=[{"name": "bad", "content": "nope"}])
        assert not body["success"]
        assert "None of the structures" in body["error"]
        assert body["failed"][0]["name"] == "bad"

    def test_the_error_names_a_cause(self, client):
        body = post(client, structures=[{"name": "bad", "content": "nope"}])
        assert "not recognized" in body["failed"][0]["error"]


class TestConcurrency:
    def test_two_requests_do_not_interleave_an_analysis(self, structure):
        # PLIP writes the protonated structure to a fixed path, so overlapping
        # analyses would read each other's file. This drives two requests at once
        # through a real event loop and checks both answers are still right --
        # a corrupted read shows up as a different fingerprint or a crash.
        import asyncio

        from app.main import InteractionsRequest, Structure, interactions

        async def drive():
            request = InteractionsRequest(
                structures=[Structure(name="pose", content=structure)]
            )
            return await asyncio.gather(
                interactions(request),
                interactions(request),
                interactions(request),
            )

        results = asyncio.run(drive())
        fingerprints = [
            tuple(response.structures[0]["fingerprint"]) for response in results
        ]
        assert len(set(fingerprints)) == 1
        assert len(fingerprints[0]) == 9

    def test_a_failed_structure_releases_the_lock(self, client, structure):
        # The lock is taken inside the loop, so an exception must not leave it
        # held -- if it did, this second request would hang rather than answer.
        post(client, structures=[{"name": "bad", "content": "nope"}])
        body = post(client, structures=[{"name": "good", "content": structure}])
        assert body["success"]


class TestRequestValidation:
    def test_rejects_an_empty_request(self, client):
        assert client.post("/interactions", json={"structures": []}).status_code == 422

    def test_rejects_too_many_structures(self, client, structure):
        response = client.post(
            "/interactions",
            json={
                "structures": [
                    {"name": str(index), "content": "x"}
                    for index in range(MAX_STRUCTURES + 1)
                ]
            },
        )
        assert response.status_code == 422

    def test_rejects_an_out_of_range_threshold(self, client, structure):
        response = client.post(
            "/interactions",
            json={
                "structures": [{"name": "pose", "content": structure}],
                "consensus_threshold": 1.5,
            },
        )
        assert response.status_code == 422

    def test_a_requested_ligand_is_passed_through(self, client, structure):
        body = post(
            client,
            structures=[{"name": "pose", "content": structure}],
            ligand="NAG",
        )
        assert body["structures"][0]["designated"].startswith("NAG")


class TestAlignEndpoint:
    """The HTTP surface of the superposition. Its arithmetic is test_align.py.

    Worth pinning separately because this is the path `align_to_reference`
    takes, and because a failure here has to come back as an error field rather
    than a 500 -- the two structures are supplied by a model, so "these are not
    the same target" is an ordinary outcome and not a bug.
    """

    def test_aligns_a_structure_on_itself(self, client, structure):
        response = client.post(
            "/align",
            json={"reference_pdb": structure, "candidate_pdb": structure},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["success"]
        assert body["rmsd"] == pytest.approx(0.0, abs=1e-3)
        assert body["matched_residues"] > 10
        assert body["overlay_pdb"]

    def test_the_overlay_puts_the_ligands_on_reserved_chains(
        self, client, structure
    ):
        body = client.post(
            "/align",
            json={"reference_pdb": structure, "candidate_pdb": structure},
        ).json()
        chains = {
            line[21]
            for line in body["overlay_pdb"].splitlines()
            if line.startswith("HETATM")
        }
        assert chains == {body["reference_ligand_chain"], body["candidate_ligand_chain"]}

    def test_contact_points_come_back_as_displacements(self, client, structure):
        reference = post(client, structures=[{"name": "ref", "content": structure}])
        points = reference["contact_points"]
        assert points, "the reference profile should carry contact points"
        body = client.post(
            "/align",
            json={
                "reference_pdb": structure,
                "candidate_pdb": structure,
                "contact_points": points,
            },
        ).json()
        assert len(body["displacements"]) == len(points)
        # Aligned against itself, every contact must read as reproduced -- which
        # is the calibration the "reached" bar exists to satisfy.
        assert body["num_far"] == 0
        assert body["num_reached"] + body["num_near"] == len(points)

    def test_a_structure_with_no_ligand_is_an_error_not_a_crash(
        self, client, structure
    ):
        receptor_only = "\n".join(
            line for line in structure.splitlines() if not line.startswith("HETATM")
        )
        body = client.post(
            "/align",
            json={"reference_pdb": structure, "candidate_pdb": receptor_only},
        ).json()
        assert body["success"] is False
        assert "ligand" in body["error"]

    def test_unparseable_input_is_an_error_not_a_crash(self, client, structure):
        body = client.post(
            "/align",
            json={"reference_pdb": structure, "candidate_pdb": "not a structure"},
        ).json()
        assert body["success"] is False
        assert body["error"]

    def test_rejects_an_out_of_range_pocket_radius(self, client, structure):
        response = client.post(
            "/align",
            json={
                "reference_pdb": structure,
                "candidate_pdb": structure,
                "pocket_radius": 0.0,
            },
        )
        assert response.status_code == 422


class TestTheOverlayComesWithTheComparison:
    """A reference structure gets superposed, not just fingerprinted.

    The comparison is the answer and the overlay illustrates it, so a pair that
    will not superpose has to leave the comparison intact -- which is why the
    overlay is None rather than an error when the fit fails.
    """

    def test_a_reference_structure_produces_an_overlay(self, client, structure):
        body = post(
            client,
            structures=[{"name": "pose", "content": structure}],
            reference_structures=[{"name": "ref", "content": structure}],
            ligand=DONEPEZIL,
        )
        assert body["overlay"]["overlay_pdb"]
        assert body["overlay"]["rmsd"] == pytest.approx(0.0, abs=1e-3)

    def test_the_overlay_measures_the_target_contacts(self, client, structure):
        body = post(
            client,
            structures=[{"name": "pose", "content": structure}],
            reference_structures=[{"name": "ref", "content": structure}],
            ligand=DONEPEZIL,
        )
        target = body["reference"]["class_fingerprint"]
        assert len(body["overlay"]["displacements"]) == len(target)
        # Compared against itself, nothing can be in the wrong subpocket.
        assert body["overlay"]["num_far"] == 0

    def test_a_hand_quoted_fingerprint_gets_no_overlay(self, client, structure):
        body = post(
            client,
            structures=[{"name": "pose", "content": structure}],
            reference_fingerprint=["A:84:aromatic"],
        )
        assert body["comparison"] is not None
        assert body["overlay"] is None

    def test_an_unalignable_reference_leaves_the_comparison_standing(
        self, client, structure
    ):
        # The reference profiles fine but its receptor is stripped, so there is
        # nothing to superpose on. The fingerprint comparison must survive it.
        ligand_only = "\n".join(
            line for line in structure.splitlines() if not line.startswith("ATOM")
        )
        body = post(
            client,
            structures=[{"name": "pose", "content": structure}],
            reference_structures=[{"name": "ref", "content": ligand_only}],
        )
        assert body["success"]
        assert body["overlay"] is None


class TestTheComparisonDeclaresItsEnsemble:
    """Whether this is the quantity a grader folding ten samples computes.

    A fold over one structure keeps every contact that pose made, so a
    one-against-one comparison is a different measurement from a ten-against-ten
    one. The counts travel with the result so the caller can say so.
    """

    def test_a_single_pose_comparison_is_not_grader_comparable(
        self, client, structure
    ):
        body = post(
            client,
            structures=[{"name": "pose", "content": structure}],
            reference_structures=[{"name": "ref", "content": structure}],
            ligand=DONEPEZIL,
        )
        assert body["comparison"]["candidate_structures"] == 1
        assert body["comparison"]["reference_structures"] == 1
        assert body["comparison"]["graded_comparable"] is False

    def test_a_full_ensemble_is_grader_comparable(self, client, structure):
        ten = [{"name": f"pose{i}", "content": structure} for i in range(10)]
        body = post(
            client,
            structures=ten,
            reference_structures=ten,
            ligand=DONEPEZIL,
        )
        assert body["comparison"]["candidate_structures"] == 10
        assert body["comparison"]["reference_structures"] == 10
        assert body["comparison"]["graded_comparable"] is True

    def test_a_hand_quoted_fingerprint_counts_as_grader_sized(
        self, client, structure
    ):
        # The caller supplied the target directly; where it came from is not
        # something this can second-guess, and warning about it would cry wolf.
        ten = [{"name": f"pose{i}", "content": structure} for i in range(10)]
        body = post(
            client,
            structures=ten,
            reference_fingerprint=["A:84:aromatic"],
        )
        assert body["comparison"]["reference_structures"] == 10
        assert body["comparison"]["graded_comparable"] is True
