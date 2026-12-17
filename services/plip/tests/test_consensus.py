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

"""Tests for the consensus fold across structures, and the comparison of two.

The fold itself is arithmetic, so these tests are about the judgment calls: that
a structure with no interactions still counts in the denominator, that duplicate
contacts within one pose are one vote rather than two, and that what fell below
the threshold is reported rather than discarded -- an interaction in 4 of 10 poses
is a real finding about the sampler.

The comparison tests pin the properties that make it usable as a design
objective: that a contact the target does not make still costs something, that
changing a contact's class on one residue costs twice, and that on the small
fingerprints real pockets produce there is almost no room for either.
"""

import pytest

from app.consensus import (
    DEFAULT_THRESHOLD,
    LARGE_ENSEMBLE_THRESHOLD,
    MAX_MINORITY_REPORTED,
    compare,
    default_threshold,
    fold,
    mismatch_budget,
)

TRP84 = "A:84:TRP:pistacking"
PHE288 = "A:288:PHE:hbond"
TYR121 = "A:121:TYR:waterbridge"


def ROUNDED(value: float):
    """`compare` rounds to four places, which is finer than any decision here."""
    return pytest.approx(value, abs=5e-5)


class TestFold:
    def test_an_interaction_in_every_structure_is_conserved(self):
        result = fold({"a": [TRP84], "b": [TRP84], "c": [TRP84]})
        assert [entry.key for entry in result.conserved] == [TRP84]
        assert result.conserved[0].fraction == 1.0
        assert result.conserved[0].sources == ["a", "b", "c"]

    def test_an_interaction_in_one_of_four_is_variable(self):
        result = fold({"a": [TRP84], "b": [], "c": [], "d": []})
        assert result.conserved == []
        assert [entry.key for entry in result.variable] == [TRP84]
        assert result.variable[0].fraction == 0.25

    def test_the_threshold_is_inclusive(self):
        # Exactly half the poses passes at the default. An interaction the
        # better-scoring half agrees on should not be dropped on a tie.
        result = fold({"a": [TRP84], "b": [TRP84], "c": [], "d": []})
        assert [entry.key for entry in result.conserved] == [TRP84]

    def test_a_stricter_threshold_moves_it_to_variable(self):
        result = fold({"a": [TRP84], "b": [TRP84], "c": [], "d": []}, threshold=0.75)
        assert result.conserved == []
        assert [entry.key for entry in result.variable] == [TRP84]

    def test_structures_with_no_interactions_still_count(self):
        # Dropping them would inflate every fraction: a pose that binds nothing
        # is evidence against the interaction, not absence of evidence.
        result = fold({"a": [TRP84], "b": [], "c": []})
        assert result.total == 3
        assert result.variable[0].fraction == pytest.approx(0.333, abs=0.001)

    def test_duplicates_within_one_structure_are_one_vote(self):
        # Three contacts in one pose out of two poses is half, not three halves.
        result = fold({"a": [TRP84, TRP84, TRP84], "b": []})
        assert result.conserved[0].count == 1
        assert result.conserved[0].fraction == 0.5

    def test_orders_by_frequency_then_residue(self):
        result = fold(
            {
                "a": [TRP84, PHE288, TYR121],
                "b": [TRP84, PHE288],
                "c": [TRP84],
            },
            threshold=0.0,
        )
        assert [entry.key for entry in result.conserved] == [TRP84, PHE288, TYR121]

    def test_parses_the_residue_out_of_the_key(self):
        entry = fold({"a": [TRP84]}).conserved[0]
        assert (entry.chain, entry.residue_number, entry.residue_name, entry.family) == (
            "A",
            84,
            "TRP",
            "pistacking",
        )

    def test_a_malformed_key_is_skipped(self):
        result = fold({"a": [TRP84, "nonsense", "A:notanumber:TRP:hbond"]})
        assert [entry.key for entry in result.conserved] == [TRP84]

    def test_folds_the_coarse_vocabulary_too(self):
        # Class keys carry no residue name, so a parser that insists on four
        # fields would silently drop the entire coarse fingerprint.
        result = fold({"a": ["A:84:aromatic"], "b": ["A:84:aromatic"]})
        assert [entry.key for entry in result.conserved] == ["A:84:aromatic"]
        assert result.conserved[0].residue_number == 84
        assert result.conserved[0].family == "aromatic"

    def test_an_empty_ensemble_folds_to_nothing(self):
        result = fold({})
        assert result.total == 0
        assert result.conserved == []
        assert result.variable == []

    def test_the_default_threshold_is_half(self):
        assert fold({"a": [TRP84]}).threshold == DEFAULT_THRESHOLD


class TestContactPoints:
    """A fingerprint key names a contact; the point says where to put an atom.

    The fold has to average over the poses that *made* the contact rather than
    over the ensemble, and has to report how far apart those poses put it --
    without the spread, a centroid of a scattered contact is a confident number
    pointing at nothing.
    """

    def test_averages_over_the_poses_that_made_the_contact(self):
        result = fold(
            {"a": [TRP84], "b": [TRP84], "c": []},
            points={"a": {TRP84: [0.0, 0.0, 0.0]}, "b": {TRP84: [2.0, 0.0, 0.0]}},
        )
        assert result.conserved[0].ligand_point == [1.0, 0.0, 0.0]

    def test_a_pose_without_the_contact_does_not_pull_the_average(self):
        # Pose "c" never made this contact, so it has no opinion about where it
        # is. Were it counted as the origin the centroid would drift off the
        # residue entirely.
        with_absent = fold(
            {"a": [TRP84], "b": [TRP84], "c": []},
            points={
                "a": {TRP84: [10.0, 0.0, 0.0]},
                "b": {TRP84: [10.0, 0.0, 0.0]},
                "c": {},
            },
        )
        assert with_absent.conserved[0].ligand_point == [10.0, 0.0, 0.0]

    def test_a_tight_contact_has_a_small_spread(self):
        result = fold(
            {"a": [TRP84], "b": [TRP84]},
            points={"a": {TRP84: [0.0, 0.0, 0.0]}, "b": {TRP84: [0.2, 0.0, 0.0]}},
        )
        assert result.conserved[0].point_spread == pytest.approx(0.1, abs=1e-3)

    def test_a_scattered_contact_has_a_large_spread(self):
        result = fold(
            {"a": [TRP84], "b": [TRP84]},
            points={"a": {TRP84: [0.0, 0.0, 0.0]}, "b": {TRP84: [6.0, 0.0, 0.0]}},
        )
        assert result.conserved[0].point_spread == pytest.approx(3.0, abs=1e-3)

    def test_no_points_leaves_the_fold_unchanged(self):
        result = fold({"a": [TRP84], "b": [TRP84]})
        assert result.conserved[0].ligand_point is None
        assert result.conserved[0].point_spread is None

    def test_the_comparison_carries_the_target_point_for_a_miss(self):
        result = compare(
            [PHE288],
            [TRP84, PHE288],
            {TRP84: [1.0, 2.0, 3.0], PHE288: [4.0, 5.0, 6.0]},
        )
        assert result.missing == [TRP84]
        assert result.target_points[TRP84] == [1.0, 2.0, 3.0]

    def test_the_comparison_drops_points_the_target_does_not_hold(self):
        # A stale point for a contact outside the target would read as a place
        # worth reaching when the target never asked for it.
        result = compare([PHE288], [PHE288], {"A:999:GLY:hbond": [0.0, 0.0, 0.0]})
        assert result.target_points == {}


class TestReporting:
    def test_groups_conserved_interactions_by_residue(self):
        result = fold(
            {
                "a": [TRP84, "A:84:TRP:hydrophobic", PHE288],
                "b": [TRP84, "A:84:TRP:hydrophobic", PHE288],
            }
        )
        residues = result.residues()
        assert residues[0]["residue_number"] == 84
        assert residues[0]["families"] == ["hydrophobic", "pistacking"]

    def test_residue_grouping_keeps_the_weakest_support(self):
        # A residue is only as well-supported as its least frequent interaction,
        # and rounding that up would overstate the evidence.
        result = fold(
            {
                "a": [TRP84, "A:84:TRP:hydrophobic"],
                "b": [TRP84],
            },
            threshold=0.5,
        )
        assert result.residues()[0]["min_fraction"] == 0.5

    def test_the_variable_list_is_capped_but_counted(self):
        many = {
            "a": [f"A:{index}:ALA:hydrophobic" for index in range(200)],
            "b": [],
            "c": [],
        }
        payload = fold(many).to_dict()
        assert len(payload["variable"]) == MAX_MINORITY_REPORTED
        assert payload["num_variable"] == 200

    def test_the_payload_carries_the_denominator(self):
        payload = fold({"a": [TRP84], "b": [TRP84]}).to_dict()
        assert payload["total_structures"] == 2
        assert payload["conserved"][0]["count"] == 2


class TestDefaultThreshold:
    def test_a_small_ensemble_keeps_half(self):
        # At three samples there is nothing finer than 2 of 3 to ask for.
        assert default_threshold(3) == DEFAULT_THRESHOLD
        assert default_threshold(7) == DEFAULT_THRESHOLD

    def test_a_large_ensemble_is_stricter(self):
        # Half of ten admits a contact five samples disagree with, and in a
        # comparison every admitted contact widens the union.
        assert default_threshold(8) == LARGE_ENSEMBLE_THRESHOLD
        assert default_threshold(10) == LARGE_ENSEMBLE_THRESHOLD


class TestCompare:
    def test_identical_fingerprints_score_one(self):
        result = compare(["A:84:aromatic"], ["A:84:aromatic"])
        assert result.similarity == 1.0
        assert result.missing == []
        assert result.extra == []

    def test_an_extra_contact_costs_even_though_nothing_is_missing(self):
        # The counter-intuitive half. Reaching further into the pocket than the
        # reference does lowers the score, which is the opposite of how
        # "maintains the same binding interactions" reads.
        target = [f"A:{n}:hydrophobic" for n in range(1, 7)]
        assert compare(target, target).similarity == 1.0
        assert compare(target + ["A:99:hydrophobic"], target).similarity == ROUNDED(6 / 7)

    def test_a_miss_costs_more_than_an_extra(self):
        # Jaccard is k/(k+d): a miss takes one off k and puts one on d, an extra
        # only puts one on d. Equal-cost is the wrong model.
        target = [f"A:{n}:hydrophobic" for n in range(1, 7)]
        missing_one = compare(target[:5], target).similarity
        added_one = compare(target + ["A:99:hydrophobic"], target).similarity
        assert missing_one == ROUNDED(5 / 6)
        assert added_one == ROUNDED(6 / 7)
        assert missing_one < added_one

    def test_a_class_change_on_one_residue_is_charged_twice(self):
        # This is the move that loses the task: swapping a hydrophobic contact
        # for a pi-stack on the same residue reads as an upgrade and scores as
        # both a miss and a false positive.
        target = ["A:67:hydrophobic", "A:19:hbond", "A:25:hbond"]
        swapped = ["A:67:aromatic", "A:19:hbond", "A:25:hbond"]
        result = compare(swapped, target)
        assert result.missing == ["A:67:hydrophobic"]
        assert result.extra == ["A:67:aromatic"]
        assert result.similarity == pytest.approx(2 / 4)

    def test_reproduces_the_best_recorded_scaffold_hop(self):
        # smdd_003_3KWZ_1, the closest type 3 has come: eight reference
        # contacts, one turned into a pi-stack and one residue added. The
        # evaluator scored it 0.70 and this is why.
        target = [
            "A:19:hbond",
            "A:25:hbond",
            "A:66:hbond",
            "A:161:hbond",
            "A:67:hydrophobic",
            "A:134:hydrophobic",
            "A:160:hydrophobic",
            "A:209:hydrophobic",
        ]
        candidate = [key for key in target if key != "A:67:hydrophobic"] + [
            "A:67:aromatic",
            "A:163:hydrophobic",
        ]
        result = compare(candidate, target)
        assert result.similarity == pytest.approx(0.70)
        assert result.missing == ["A:67:hydrophobic"]
        assert result.extra == ["A:67:aromatic", "A:163:hydrophobic"]

    def test_names_what_is_missing_and_what_is_extra_separately(self):
        # Same cost, different fix: a miss needs a group that reaches the
        # residue, an extra needs one removed.
        result = compare(["A:1:hbond", "A:9:hydrophobic"], ["A:1:hbond", "A:5:hbond"])
        assert result.missing == ["A:5:hbond"]
        assert result.extra == ["A:9:hydrophobic"]
        assert result.shared == ["A:1:hbond"]

    def test_orders_by_residue_number_not_lexically(self):
        result = compare([], ["A:100:hbond", "A:9:hbond", "A:20:hbond"])
        assert result.missing == ["A:9:hbond", "A:20:hbond", "A:100:hbond"]

    def test_two_empty_fingerprints_score_zero_not_one(self):
        # A pose that contacts nothing has not reproduced a binding mode, and
        # 0/0 reported as agreement would read as a pass.
        assert compare([], []).similarity == 0.0

    def test_carries_both_sizes(self):
        result = compare(["A:1:hbond", "A:2:hbond"], ["A:1:hbond"])
        assert (result.candidate_size, result.target_size) == (2, 1)


class TestAgreesWithAnIndependentImplementation:
    """Real fingerprint pairs, scored by a Jaccard written elsewhere.

    SMDD-Bench's `metrics/interaction.py` computes the same quantity from its
    own code. Over all 52 of its scaffold-hopping tasks the two agree to
    max |delta| 0.0, which matters because an agent optimising a similarity that
    differs from the one it is scored on is optimising the wrong thing. These
    four pin the spread: the smallest target in the corpus, a perfect
    reproduction, the median, and the largest.
    """

    @pytest.mark.parametrize(
        "expected,target,candidate",
        [
            # smdd_003_7OKM_1 -- three contacts, reproduced exactly.
            (1.0, ["A:114:hbond", "A:50:hbond", "A:57:hydrophobic"],
             ["A:114:hbond", "A:50:hbond", "A:57:hydrophobic"]),
            # smdd_003_1JVP_1 -- six contacts, witness adds one of its own.
            (0.8571,
             ["P:134:hydrophobic", "P:18:hydrophobic", "P:31:hydrophobic",
              "P:80:hydrophobic", "P:82:hydrophobic", "P:83:hbond"],
             ["P:134:hydrophobic", "P:18:hydrophobic", "P:31:hydrophobic",
              "P:64:hydrophobic", "P:80:hydrophobic", "P:82:hydrophobic",
              "P:83:hbond"]),
            # smdd_003_3KWZ_1 -- the median target size, witness adds one.
            (0.8889,
             ["A:134:hydrophobic", "A:160:hydrophobic", "A:161:hbond",
              "A:19:hbond", "A:209:hydrophobic", "A:25:hbond", "A:66:hbond",
              "A:67:hydrophobic"],
             ["A:134:hydrophobic", "A:160:hydrophobic", "A:161:hbond",
              "A:19:hbond", "A:209:hydrophobic", "A:25:hbond",
              "A:61:hydrophobic", "A:66:hbond", "A:67:hydrophobic"]),
            # smdd_003_4RRS_0 -- seventeen contacts, two missed and one added.
            (0.8333,
             ["A:114:hydrophobic", "A:116:hydrophobic", "A:121:hydrophobic",
              "A:124:hydrophobic", "A:132:hydrophobic", "A:236:hbond",
              "A:238:hbond", "A:36:hydrophobic", "A:40:hbond",
              "A:75:hydrophobic", "A:76:hbond", "A:76:hydrophobic",
              "A:77:aromatic", "A:77:hydrophobic", "A:78:hbond", "A:79:hbond",
              "A:79:hydrophobic"],
             ["A:114:hydrophobic", "A:116:hydrophobic", "A:124:hydrophobic",
              "A:132:hydrophobic", "A:234:hbond", "A:236:hbond", "A:238:hbond",
              "A:36:hydrophobic", "A:40:hbond", "A:75:hydrophobic",
              "A:76:hbond", "A:76:hydrophobic", "A:77:hydrophobic",
              "A:78:hbond", "A:79:hbond", "A:79:hydrophobic"]),
        ],
    )
    def test_reproduces_the_published_score(self, expected, target, candidate):
        assert compare(candidate, target).similarity == ROUNDED(expected)


class TestMismatchBudget:
    def test_the_smallest_targets_afford_no_extras_at_all(self):
        # Three contacts is the smallest reference in the type-3 corpus, and a
        # single extra contact already fails it: 3/4 is not > 0.75.
        assert mismatch_budget(3, 0.75) == {"max_missing": 0, "max_extra": 0}

    def test_a_typical_target_affords_one_miss_or_two_extras(self):
        # Median reference fingerprint is eight entries.
        assert mismatch_budget(8, 0.75) == {"max_missing": 1, "max_extra": 2}

    def test_the_two_trade_against_each_other(self):
        # Spending from both at once is exactly what a class swap does, and the
        # budget quotes each in isolation, so the pair is an upper bound rather
        # than an allowance that can be taken twice.
        target = [f"A:{n}:hbond" for n in range(1, 7)]
        assert mismatch_budget(6, 0.75) == {"max_missing": 1, "max_extra": 1}
        one_of_each = target[1:] + ["A:99:hbond"]
        assert compare(one_of_each, target).similarity == ROUNDED(5 / 7)

    def test_a_larger_target_is_more_forgiving(self):
        assert mismatch_budget(18, 0.75)["max_missing"] >= 2
        assert mismatch_budget(18, 0.75)["max_extra"] >= 5

    def test_a_looser_bar_affords_more(self):
        loose = mismatch_budget(8, 0.5)
        strict = mismatch_budget(8, 0.75)
        assert loose["max_missing"] > strict["max_missing"]
        assert loose["max_extra"] > strict["max_extra"]
