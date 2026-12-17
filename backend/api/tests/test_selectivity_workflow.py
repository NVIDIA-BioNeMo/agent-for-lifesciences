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

"""The measurement half of the selectivity workflow, asserted on the node.

A selectivity score is a difference of two docking runs, so its validity is a
property of *how the two calls were made* and not of anything visible in the
answer. These tests read the arguments the node actually sent, because that is
the only place the invariant is observable: a drifted box produces a number
that looks exactly like a measurement.

Nothing here runs Vina, PLIP or RDKit. The node is driven against a recorded
``_run_tool``, which is the same seam the registry sits behind in production.
"""

import pytest
from api.graph.workflows import selectivity
from api.graph.workflows.selectivity import (
    CONFORMER_SEED,
    MAX_LIGANDS,
    PROTOCOL,
    contacts_node,
    conformers_node,
    intake_node,
    paired_dock_node,
    protocol_overrides,
    record_node,
    render_report,
)
from api.tools.base import ToolResult


def receptor(label, ref, center, lining=()):
    return {
        "label": label,
        "ref": ref,
        "holo_ref": ref,
        "pdb_id": "",
        "center": list(center),
        "center_rule": "adenine centroid",
        "center_source": "ATP in chain A",
        "lining": [{"chain": "A", "number": n, "name": s} for n, s in lining],
    }


def state(conformers, **overrides):
    base = {
        "protocol": dict(PROTOCOL),
        "receptors": {
            "target": receptor("PGK2", "pdb_target", (1.0, 2.0, 3.0)),
            "counter": receptor("PGK1", "pdb_counter", (40.0, 50.0, 60.0)),
        },
        "correspondence": {
            "identity": 0.89,
            "holds": True,
            "summary": "16/18 identical",
            "discriminating": [
                {
                    "target": {"number": 242, "name": "TYR", "chain": "A"},
                    "counter": {"number": 241, "name": "PHE", "chain": "A"},
                }
            ],
        },
        "conformers": conformers,
        "paired_scores": [],
        "blocked": "",
    }
    base.update(overrides)
    return base


class Recorder:
    """Stands in for ``_run_tool``, recording every call and its arguments."""

    def __init__(self, responses=None):
        self.calls = []
        self.responses = responses or {}

    async def __call__(self, tool_name, arguments):
        self.calls.append((tool_name, arguments))
        response = self.responses.get(tool_name)
        if callable(response):
            return response(arguments)
        if response is not None:
            return response
        return ToolResult.text("ok")

    def arguments(self, tool_name):
        return [args for name, args in self.calls if name == tool_name]


def docked(affinity, pose_ref="pdb_pose"):
    return ToolResult.data_reference(
        reference=pose_ref,
        data_type="pdb",
        message="docked",
        metadata={"affinity_kcal_mol": affinity},
    )


def dock_by_receptor(scores):
    """Return a vina responder keyed on which receptor was asked for."""

    def respond(arguments):
        ref = arguments["receptor_pdb_ref"]
        outcome = scores[ref]
        if isinstance(outcome, str):
            return ToolResult.error(outcome)
        return docked(outcome, pose_ref=f"pose_{ref}")

    return respond


@pytest.fixture
def run_tool(monkeypatch):
    def install(responses=None):
        recorder = Recorder(responses)
        monkeypatch.setattr(selectivity, "_run_tool", recorder)
        return recorder

    return install


@pytest.mark.asyncio
class TestTheProtocolIsNotNegotiable:
    """The reason this is a node and not an agent loop."""

    async def test_both_receptors_are_docked_with_identical_arguments(self, run_tool):
        recorder = run_tool(
            {"vina_dock": dock_by_receptor({"pdb_target": -9.5, "pdb_counter": -7.0})}
        )

        await paired_dock_node(state([{"smiles": "CCO", "ref": "sdf_1"}]))

        on, off = recorder.arguments("vina_dock")
        shared = ("size_x", "size_y", "size_z", "exhaustiveness", "ligand_sdf_ref")
        assert {k: on[k] for k in shared} == {k: off[k] for k in shared}
        assert on["receptor_pdb_ref"] != off["receptor_pdb_ref"]

    async def test_the_box_comes_from_the_protocol_not_from_vinas_defaults(
        self, run_tool
    ):
        """vina_dock defaults to a 20 A box and exhaustiveness 16 when asked
        for neither. Reinstating those silently is the whole failure mode."""
        recorder = run_tool(
            {"vina_dock": dock_by_receptor({"pdb_target": -9.5, "pdb_counter": -7.0})}
        )

        await paired_dock_node(state([{"smiles": "CCO", "ref": "sdf_1"}]))

        for arguments in recorder.arguments("vina_dock"):
            assert arguments["size_x"] == PROTOCOL["size_x"]
            assert arguments["exhaustiveness"] == PROTOCOL["exhaustiveness"]

    async def test_a_protocol_missing_a_key_raises_rather_than_defaulting(
        self, run_tool
    ):
        run_tool({"vina_dock": dock_by_receptor({"pdb_target": -9.5, "pdb_counter": -7.0})})
        thin = state([{"smiles": "CCO", "ref": "sdf_1"}])
        thin["protocol"] = {"size_x": 22.0, "size_y": 22.0, "size_z": 22.0}

        with pytest.raises(KeyError):
            await paired_dock_node(thin)

    def test_the_default_box_holds_the_measured_value(self):
        """16 A, not vina's 20 and not the 22 this used to carry. Redocking
        nine BET co-crystals recovers every pose at 16 A and seven of nine at
        22, because the extra room lets a decoy basin out-score the native
        one. Asserted so the value cannot drift back without a reason."""
        assert PROTOCOL["size_x"] == PROTOCOL["size_y"] == PROTOCOL["size_z"] == 16.0

    async def test_the_water_decision_is_part_of_the_protocol(self, run_tool):
        """Hydrating one receptor and not the other would make the delta a
        measurement of hydration. It is read from the protocol for the same
        reason the box is: one source, so the two sides cannot disagree."""
        recorder = run_tool(
            {"vina_dock": dock_by_receptor({"pdb_target": -9.5, "pdb_counter": -7.0})}
        )
        wet = state([{"smiles": "CCO", "ref": "sdf_1"}])
        wet["protocol"]["remove_water"] = False

        await paired_dock_node(wet)

        assert [a["remove_water"] for a in recorder.arguments("vina_dock")] == [
            False,
            False,
        ]

    async def test_waters_are_stripped_unless_the_protocol_says_otherwise(
        self, run_tool
    ):
        recorder = run_tool(
            {"vina_dock": dock_by_receptor({"pdb_target": -9.5, "pdb_counter": -7.0})}
        )

        await paired_dock_node(state([{"smiles": "CCO", "ref": "sdf_1"}]))

        assert all(a["remove_water"] for a in recorder.arguments("vina_dock"))

    async def test_each_receptor_gets_its_own_centre(self, run_tool):
        recorder = run_tool(
            {"vina_dock": dock_by_receptor({"pdb_target": -9.5, "pdb_counter": -7.0})}
        )

        await paired_dock_node(state([{"smiles": "CCO", "ref": "sdf_1"}]))

        on, off = recorder.arguments("vina_dock")
        assert (on["center_x"], on["center_y"], on["center_z"]) == (1.0, 2.0, 3.0)
        assert (off["center_x"], off["center_y"], off["center_z"]) == (40.0, 50.0, 60.0)

    async def test_both_sides_dock_the_same_conformer(self, run_tool):
        """Two embeddings of one SMILES are two molecules to a docking engine."""
        recorder = run_tool(
            {"vina_dock": dock_by_receptor({"pdb_target": -9.5, "pdb_counter": -7.0})}
        )

        await paired_dock_node(state([{"smiles": "CCO", "ref": "sdf_1"}]))

        refs = {a["ligand_sdf_ref"] for a in recorder.arguments("vina_dock")}
        assert refs == {"sdf_1"}

    def test_protocol_overrides_accepts_scoring_hydrate_flex_ph_and_rejects_remove_water(self):
        from api.graph.workflows.selectivity import protocol_overrides

        parsed = protocol_overrides(
            {
                "scoring": "ad4",
                "hydrate": True,
                "flex_residues": ["A:TYR242", "A:ASP375"],
                "ph": 7.4,
                "gnina_rescore": True,
            }
        )
        assert parsed == {
            "scoring": "ad4",
            "hydrate": True,
            "flex_residues": ["A:TYR242", "A:ASP375"],
            "ph": 7.4,
            "gnina_rescore": True,
        }

        with pytest.raises(ValueError, match="not an overridable"):
            protocol_overrides({"remove_water": False})
        with pytest.raises(ValueError, match="scoring must be one of"):
            protocol_overrides({"scoring": "invalid_sf"})
        with pytest.raises(ValueError, match="ph must be between"):
            protocol_overrides({"ph": 20.0})


@pytest.mark.asyncio
class TestAHalfMeasurementIsNotAResult:
    async def test_a_one_sided_failure_yields_a_reason_and_no_delta(self, run_tool):
        run_tool(
            {
                "vina_dock": dock_by_receptor(
                    {"pdb_target": -9.5, "pdb_counter": "receptor preparation failed"}
                )
            }
        )

        result = await paired_dock_node(state([{"smiles": "CCO", "ref": "sdf_1"}]))

        row = result["paired_scores"][0]
        assert row["status"] == "failed"
        assert "delta" not in row
        assert "PGK1" in row["reason"]

    async def test_a_ligand_with_no_conformer_is_a_row_not_a_crash(self, run_tool):
        run_tool({"vina_dock": dock_by_receptor({"pdb_target": -9.5, "pdb_counter": -7.0})})

        result = await paired_dock_node(
            state(
                [
                    {"smiles": "CCO", "ref": "sdf_1"},
                    {"smiles": "not-a-molecule", "error": "SMILES did not parse"},
                ]
            )
        )

        statuses = {r["smiles"]: r["status"] for r in result["paired_scores"]}
        assert statuses == {"CCO": "scored", "not-a-molecule": "failed"}

    async def test_a_ligand_that_fails_on_both_sides_is_not_docked_twice_more(
        self, run_tool
    ):
        run_tool(
            {
                "vina_dock": dock_by_receptor(
                    {"pdb_target": "no box", "pdb_counter": "no box"}
                )
            }
        )

        result = await paired_dock_node(state([{"smiles": "CCO", "ref": "sdf_1"}]))

        assert result["blocked"]
        assert "no selectivity to report" in result["blocked"]

    async def test_docking_without_an_affinity_is_a_failure_not_a_zero(self, run_tool):
        run_tool(
            {
                "vina_dock": lambda a: ToolResult.data_reference(
                    reference="pdb_pose", data_type="pdb", message="", metadata={}
                )
            }
        )

        result = await paired_dock_node(state([{"smiles": "CCO", "ref": "sdf_1"}]))

        assert result["paired_scores"][0]["status"] == "failed"


@pytest.mark.asyncio
class TestTheDelta:
    async def test_negative_delta_means_selective_for_the_on_target(self, run_tool):
        run_tool(
            {"vina_dock": dock_by_receptor({"pdb_target": -9.5, "pdb_counter": -7.0})}
        )

        result = await paired_dock_node(state([{"smiles": "CCO", "ref": "sdf_1"}]))

        row = result["paired_scores"][0]
        assert row["delta"] == pytest.approx(-2.5)

    async def test_the_sign_flips_for_an_off_target_binder(self, run_tool):
        run_tool(
            {"vina_dock": dock_by_receptor({"pdb_target": -7.0, "pdb_counter": -9.5})}
        )

        result = await paired_dock_node(state([{"smiles": "CCO", "ref": "sdf_1"}]))

        assert result["paired_scores"][0]["delta"] == pytest.approx(2.5)


class TestTheDeltaRanksCorrectly:
    def test_the_ledger_ranks_the_delta_in_the_right_direction(self):
        """best_candidate must not pick the least selective molecule."""
        from api.conversations.candidates import is_lower_better

        assert is_lower_better("selectivity_delta")


@pytest.fixture
def embedder(monkeypatch):
    """Stand in for the rdkit service's /smiles-to-sdf."""

    def install(outcomes):
        calls = []

        async def embed(smiles):
            calls.append(smiles)
            outcome = outcomes.get(smiles, "SDF")
            if isinstance(outcome, Exception):
                return {"smiles": smiles, "error": str(outcome)}
            return {"smiles": smiles, "sdf": outcome}

        stored = []

        async def store_sdf(text, description):
            stored.append(text)
            return f"sdf_{len(stored)}"

        monkeypatch.setattr(selectivity, "_embed", embed)
        monkeypatch.setattr(selectivity, "_store_sdf", store_sdf)
        return calls, stored

    return install


@pytest.mark.asyncio
class TestConformers:
    async def test_each_ligand_is_embedded_once(self, embedder):
        """Once, not once per receptor: two embeddings are two molecules."""
        calls, stored = embedder({})

        result = await conformers_node({"ligands": ["CCO", "CCC"]})

        assert calls == ["CCO", "CCC"]
        assert len(stored) == 2
        assert [row["ref"] for row in result["conformers"]] == ["sdf_1", "sdf_2"]

    async def test_a_ligand_that_will_not_embed_is_a_row_not_a_crash(self, embedder):
        embedder({"bad": RuntimeError("SMILES did not parse")})

        result = await conformers_node({"ligands": ["CCO", "bad"]})

        rows = {row["smiles"]: row for row in result["conformers"]}
        assert rows["CCO"]["ref"] == "sdf_1"
        assert "did not parse" in rows["bad"]["error"]
        assert "blocked" not in result

    async def test_every_ligand_failing_blocks_and_says_why(self, embedder):
        embedder({"x": RuntimeError("conformer service failed")})

        result = await conformers_node({"ligands": ["x"]})

        assert "nothing could be docked" in result["blocked"]
        assert "conformer service failed" in result["blocked"]




@pytest.mark.asyncio
class TestIntakeRefusesABadComparison:
    async def test_two_different_pockets_are_not_docked_at_all(
        self, monkeypatch, run_tool
    ):
        """Scoring first and checking later would spend hours to learn this."""
        run_tool()

        async def resolve(side):
            lining = (
                [("TRP", 10), ("ARG", 11), ("GLU", 12), ("HIS", 13)]
                if side["label"] == "PGK1"
                else [("GLY", 10), ("ALA", 11), ("VAL", 12), ("TYR", 13)]
            )
            from api.graph.workflows.pocket import LiningResidue, PocketCenter

            return {
                "label": side["label"],
                "ref": f"pdb_{side['label']}",
                "holo_ref": f"pdb_{side['label']}",
                "pdb_id": "",
                "center": PocketCenter(0.0, 0.0, 0.0, "adenine centroid", "ATP"),
                "lining": [
                    LiningResidue("A", n, name, 3.0) for name, n in lining
                ],
            }

        monkeypatch.setattr(selectivity, "_resolve_receptor", resolve)

        result = await intake_node(
            {
                "inputs": {
                    "ligands": ["CCO"],
                    "target": {"label": "PGK2", "pdb_id": "AAAA"},
                    "counter": {"label": "PGK1", "pdb_id": "BBBB"},
                }
            }
        )

        assert "not on the same pocket" in result["blocked"]
        assert "protocol" not in result

    async def test_too_many_ligands_is_refused_before_anything_is_fetched(
        self, run_tool
    ):
        recorder = run_tool()

        result = await intake_node(
            {
                "inputs": {
                    "ligands": [f"C{'C' * i}" for i in range(MAX_LIGANDS + 1)],
                    "target": {"label": "PGK2", "pdb_id": "AAAA"},
                    "counter": {"label": "PGK1", "pdb_id": "BBBB"},
                }
            }
        )

        assert str(MAX_LIGANDS) in result["blocked"]
        assert recorder.calls == []

    async def test_no_ligands_is_refused(self, run_tool):
        run_tool()

        result = await intake_node({"inputs": {"ligands": []}})

        assert "No ligands" in result["blocked"]


@pytest.mark.asyncio
class TestDiscriminatingContacts:
    """A delta without a differential contact is a scoring artifact."""

    def scored_state(self):
        return state(
            [],
            paired_scores=[
                {
                    "smiles": "CCO",
                    "status": "scored",
                    "target_score": -9.5,
                    "counter_score": -7.0,
                    "delta": -2.5,
                    "target_pose_ref": "pose_target",
                    "counter_pose_ref": "pose_counter",
                }
            ],
        )

    async def test_a_pose_touching_the_substituted_residue_is_marked_engaged(
        self, run_tool
    ):
        run_tool(
            {
                "plip_interactions": lambda a: ToolResult.text(
                    "profiled",
                    metadata={
                        "fingerprints": {
                            a["structure_refs"][0]: ["A:242:TYR:hydrophobic"]
                        }
                    },
                )
            }
        )

        result = await contacts_node(self.scored_state())

        assert result["paired_scores"][0]["discriminating_contact"]["engaged"]

    async def test_a_pose_touching_only_conserved_residues_is_not(self, run_tool):
        run_tool(
            {
                "plip_interactions": lambda a: ToolResult.text(
                    "profiled",
                    metadata={
                        "fingerprints": {
                            a["structure_refs"][0]: ["A:313:GLY:hydrophobic"]
                        }
                    },
                )
            }
        )

        result = await contacts_node(self.scored_state())

        assert result["paired_scores"][0]["discriminating_contact"]["engaged"] is False

    async def test_a_failed_profile_says_unknown_rather_than_no(self, run_tool):
        """'We did not look' and 'we looked and found nothing' are different."""
        run_tool({"plip_interactions": ToolResult.error("PLIP service unreachable")})

        result = await contacts_node(self.scored_state())

        assert result["paired_scores"][0]["discriminating_contact"] is None


@pytest.mark.asyncio
class TestTheLedger:
    async def test_every_scored_row_is_recorded_with_the_delta(self, run_tool):
        recorder = run_tool()

        await record_node(
            state(
                [],
                paired_scores=[
                    {
                        "smiles": "CCO",
                        "status": "scored",
                        "target_score": -9.5,
                        "counter_score": -7.0,
                        "delta": -2.5,
                        "target_pose_ref": "a",
                        "counter_pose_ref": "b",
                    }
                ],
            )
        )

        recorded = recorder.arguments("record_candidates")[0]["candidates"]
        assert recorded[0]["scores"]["selectivity_delta"] == -2.5
        assert recorded[0]["scores"]["affinity_pgk2"] == -9.5
        assert recorded[0]["scores"]["affinity_pgk1"] == -7.0

    async def test_the_note_records_the_protocol_the_number_came_from(self, run_tool):
        recorder = run_tool()

        await record_node(
            state(
                [],
                paired_scores=[
                    {
                        "smiles": "CCO",
                        "status": "scored",
                        "target_score": -9.5,
                        "counter_score": -7.0,
                        "delta": -2.5,
                        "target_pose_ref": "a",
                        "counter_pose_ref": "b",
                    }
                ],
            )
        )

        note = recorder.arguments("record_candidates")[0]["candidates"][0]["notes"]
        assert str(CONFORMER_SEED) in note
        assert str(PROTOCOL["exhaustiveness"]) in note

    async def test_failed_rows_never_reach_the_ledger(self, run_tool):
        recorder = run_tool()

        await record_node(
            state(
                [],
                paired_scores=[
                    {"smiles": "CCO", "status": "failed", "reason": "no conformer"}
                ],
            )
        )

        assert recorder.arguments("record_candidates") == []


class TestTheReport:
    def test_a_blocked_run_says_so_instead_of_showing_an_empty_table(self):
        report = render_report(
            state([], blocked="The two boxes are not on the same pocket.")
        )

        assert "did not run" in report
        assert "not on the same pocket" in report

    def test_the_report_states_the_protocol_both_sides_used(self):
        report = render_report(
            state(
                [],
                paired_scores=[
                    {
                        "smiles": "CCO",
                        "status": "scored",
                        "target_score": -9.5,
                        "counter_score": -7.0,
                        "delta": -2.5,
                        "target_pose_ref": "a",
                        "counter_pose_ref": "b",
                    }
                ],
            )
        )

        assert "identical on both sides" in report
        assert str(CONFORMER_SEED) in report

    def test_rows_are_ordered_most_selective_first(self):
        report = render_report(
            state(
                [],
                paired_scores=[
                    {
                        "smiles": "WEAK",
                        "status": "scored",
                        "target_score": -7.0,
                        "counter_score": -7.1,
                        "delta": 0.1,
                        "target_pose_ref": "a",
                        "counter_pose_ref": "b",
                    },
                    {
                        "smiles": "STRONG",
                        "status": "scored",
                        "target_score": -9.5,
                        "counter_score": -7.0,
                        "delta": -2.5,
                        "target_pose_ref": "c",
                        "counter_pose_ref": "d",
                    },
                ],
            )
        )

        assert report.index("STRONG") < report.index("WEAK")

    def test_unmeasured_ligands_are_listed_with_their_reason(self):
        report = render_report(
            state(
                [],
                paired_scores=[
                    {
                        "smiles": "BAD",
                        "status": "failed",
                        "reason": "PGK1: receptor preparation failed",
                    }
                ],
            )
        )

        assert "Not measured" in report
        assert "receptor preparation failed" in report

    def test_the_discriminating_positions_are_named(self):
        report = render_report(
            state(
                [],
                paired_scores=[
                    {
                        "smiles": "CCO",
                        "status": "scored",
                        "target_score": -9.5,
                        "counter_score": -7.0,
                        "delta": -2.5,
                        "target_pose_ref": "a",
                        "counter_pose_ref": "b",
                    }
                ],
            )
        )

        assert "TYR242/PHE241" in report


class TestTheDeclaredSeed:
    def test_it_matches_the_service_that_actually_embeds(self):
        """The report quotes this number as part of the protocol, so it has to
        be the seed the rdkit service actually uses."""
        from pathlib import Path

        source = Path(__file__).resolve().parents[3].joinpath(
            "services", "rdkit", "app", "molecule.py"
        )
        assert f"randomSeed = {CONFORMER_SEED}" in source.read_text(encoding="utf-8")


class TestOverridingTheProtocol:
    """A caller may change the box and the search effort, and nothing else.

    The protocol is a default rather than a fixed rule, because what makes a
    difference of two docking scores readable is that both sides used the
    same numbers -- not that the numbers are the same for everyone. What an
    override must never do is fail quietly: both sides read one dict, so a
    dropped override returns the default answer labelled as the requested
    one, and the report quotes the protocol it believes it used.
    """

    def test_the_box_and_the_effort_can_be_changed(self):
        assert protocol_overrides({"size_x": 24.0, "exhaustiveness": 8}) == {
            "size_x": 24.0,
            "exhaustiveness": 8,
        }

    def test_exhaustiveness_comes_back_as_an_integer(self):
        effort = protocol_overrides({"exhaustiveness": 16.0})["exhaustiveness"]
        assert effort == 16
        assert isinstance(effort, int)

    def test_hydration_cannot_be_overridden(self):
        """Whether the receptors keep their waters is decided by whether the
        two structures share any, which is a fact about them. A caller who
        set it by hand could ask for dry receptors that have already had
        their waters put back."""
        with pytest.raises(ValueError, match="remove_water"):
            protocol_overrides({"remove_water": True})

    def test_an_unknown_key_is_refused_rather_than_ignored(self):
        with pytest.raises(ValueError, match="num_modes"):
            protocol_overrides({"num_modes": 20})

    @pytest.mark.parametrize(
        "raw",
        [
            {"size_x": 0.0},
            {"size_x": 200.0},
            {"exhaustiveness": 0},
            {"exhaustiveness": 999},
        ],
    )
    def test_a_value_out_of_range_is_refused(self, raw):
        with pytest.raises(ValueError):
            protocol_overrides(raw)

    def test_a_value_that_is_not_a_number_is_refused(self):
        with pytest.raises(ValueError, match="number"):
            protocol_overrides({"size_x": "wide"})

    def test_none_is_skipped_so_an_unset_argument_is_not_an_override(self):
        assert protocol_overrides({"size_x": None, "exhaustiveness": 8}) == {
            "exhaustiveness": 8
        }

    def test_nothing_given_changes_nothing(self):
        assert protocol_overrides({}) == {}
