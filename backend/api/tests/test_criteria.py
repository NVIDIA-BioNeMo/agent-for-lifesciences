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

"""Tests for the criterion arithmetic.

Every case in here is taken from a lead-optimization task that was lost to the
rule it exercises, so the numbers are the real ones rather than round examples.
"""

from api.criteria import (
    evaluate_criteria,
    failures,
    narrowest,
    render,
)


def only(criteria):
    verdicts, problems = evaluate_criteria(criteria)
    assert problems == [], problems
    assert len(verdicts) == 1
    return verdicts[0]


class TestHoldConstantDirections:
    """The misreading that discarded working molecules in six tasks."""

    def test_increase_tolerance_permits_any_decrease(self):
        # smdd_004_CA2_4 measured solubility -3.2212 against a baseline of
        # -4.0676 with a 0.5 "decrease tolerance", read it as a two-sided
        # window, and threw the molecule away. It passes.
        verdict = only(
            [
                {
                    "name": "solubility",
                    "value": -3.2212,
                    "baseline": -4.0676,
                    "tolerance": 0.5,
                    "direction": "decrease",
                }
            ]
        )
        assert verdict.passed
        assert verdict.margin > 1

    def test_increase_tolerance_catches_a_rise(self):
        # smdd_004_CYP1B1_2: hERG rose 0.165 against a 0.1 tolerance.
        verdict = only(
            [
                {
                    "name": "herg",
                    "value": 0.6287,
                    "baseline": 0.4637,
                    "tolerance": 0.1,
                    "direction": "increase",
                }
            ]
        )
        assert not verdict.passed
        assert verdict.margin < 0

    def test_a_large_fall_passes_an_increase_tolerance(self):
        # smdd_004_CYP1B1_2 again: clearance fell 46 units, which the grader
        # records as passed and the agent rejected.
        verdict = only(
            [
                {
                    "name": "clearance",
                    "value": 39.7,
                    "baseline": 85.6569,
                    "tolerance": 5.0,
                    "direction": "increase",
                }
            ]
        )
        assert verdict.passed

    def test_change_is_the_two_sided_window(self):
        verdict = only(
            [
                {
                    "name": "bbb",
                    "value": 0.6665,
                    "baseline": 0.5439,
                    "tolerance": 0.1,
                    "direction": "change",
                }
            ]
        )
        assert not verdict.passed

    def test_change_is_the_default_direction(self):
        # Unstated direction must not silently become the permissive reading.
        verdict = only(
            [{"name": "bbb", "value": 0.70, "baseline": 0.55, "tolerance": 0.1}]
        )
        assert not verdict.passed
        assert "change" in verdict.detail


class TestObjectives:
    def test_a_near_miss_fails_at_full_precision(self):
        # smdd_004_BCL6_14 lost the task here: 0.0998 of improvement against a
        # 0.1 threshold, displayed elsewhere as 0.349 vs 0.449 and read as
        # exactly 0.100.
        verdict = only(
            [
                {
                    "name": "ames",
                    "value": 0.3489790052175522,
                    "baseline": 0.4488,
                    "threshold": 0.1,
                    "direction": "minimize",
                }
            ]
        )
        assert not verdict.passed
        assert "0.099821" in verdict.detail

    def test_maximize_measures_improvement_upwards(self):
        verdict = only(
            [
                {
                    "name": "bbb",
                    "value": 0.6255,
                    "baseline": 0.5847,
                    "threshold": 0.1,
                    "direction": "maximize",
                }
            ]
        )
        assert not verdict.passed
        assert "+0.0408" in verdict.detail

    def test_a_property_moving_the_wrong_way_reads_as_negative(self):
        # smdd_004_Cathepsin_K_13: clearance got worse by 4.66 and the agent
        # described it as "9.7 above target" rather than as a regression.
        verdict = only(
            [
                {
                    "name": "clearance",
                    "value": 52.1832,
                    "baseline": 47.5219,
                    "threshold": 5.0,
                    "direction": "minimize",
                }
            ]
        )
        assert not verdict.passed
        assert "-4.6613" in verdict.detail


class TestBounds:
    def test_a_maximum_passes_and_reports_margin(self):
        verdict = only([{"name": "molecular_weight", "value": 379.4, "max": 600}])
        assert verdict.passed
        assert verdict.margin > 0

    def test_a_similarity_floor_catches_the_wrong_scaffold(self):
        # smdd_004_CA2_0 submitted at 0.5957 believing it had 0.7609.
        verdict = only([{"name": "tanimoto", "value": 0.5957, "min": 0.7}])
        assert not verdict.passed

    def test_a_range_is_decided_by_its_nearer_side(self):
        verdict = only([{"name": "logp", "value": 4.96, "min": -1, "max": 5}])
        assert verdict.passed
        assert verdict.margin < 0.01


class TestReportedChecks:
    def test_a_boolean_check_needs_no_scale(self):
        verdict = only([{"name": "pains", "passed": True}])
        assert verdict.passed
        assert verdict.margin is None

    def test_a_failing_boolean_check_is_a_failure(self):
        verdict = only([{"name": "brenk", "passed": False}])
        assert not verdict.passed


class TestMalformedCriteria:
    def test_a_value_with_no_requirement_is_a_problem(self):
        _, problems = evaluate_criteria([{"name": "herg", "value": 0.45}])
        assert problems and "no requirement" in problems[0]

    def test_a_missing_value_is_a_problem(self):
        _, problems = evaluate_criteria([{"name": "herg", "tolerance": 0.1}])
        assert problems and "numeric `value`" in problems[0]

    def test_a_tolerance_without_a_baseline_is_a_problem(self):
        _, problems = evaluate_criteria(
            [{"name": "herg", "value": 0.45, "tolerance": 0.1}]
        )
        assert problems and "baseline" in problems[0]

    def test_an_unknown_direction_is_a_problem(self):
        _, problems = evaluate_criteria(
            [
                {
                    "name": "herg",
                    "value": 0.45,
                    "baseline": 0.4,
                    "tolerance": 0.1,
                    "direction": "sideways",
                }
            ]
        )
        assert problems and "sideways" in problems[0]

    def test_tolerance_and_threshold_together_are_a_problem(self):
        _, problems = evaluate_criteria(
            [
                {
                    "name": "affinity",
                    "value": -1.5,
                    "baseline": -1.7,
                    "tolerance": 0.3,
                    "threshold": 0.3,
                }
            ]
        )
        assert problems and "two requirements" in problems[0]

    def test_a_nameless_criterion_is_a_problem(self):
        _, problems = evaluate_criteria([{"value": 1.0, "max": 2.0}])
        assert problems and "no `name`" in problems[0]

    def test_a_non_list_is_a_problem(self):
        _, problems = evaluate_criteria({"name": "herg"})
        assert problems and "must be a list" in problems[0]

    def test_good_criteria_survive_alongside_bad_ones(self):
        verdicts, problems = evaluate_criteria(
            [
                {"name": "molecular_weight", "value": 379.4, "max": 600},
                {"name": "herg", "value": 0.45},
            ]
        )
        assert len(verdicts) == 1
        assert len(problems) == 1


class TestSelectionHelpers:
    @staticmethod
    def panel():
        verdicts, _ = evaluate_criteria(
            [
                {"name": "molecular_weight", "value": 379.4, "max": 600},
                {
                    "name": "cyp3a4",
                    "value": 0.3042,
                    "baseline": 0.4153,
                    "threshold": 0.1,
                    "direction": "minimize",
                },
                {
                    "name": "ames",
                    "value": 0.3489790052175522,
                    "baseline": 0.4488,
                    "threshold": 0.1,
                    "direction": "minimize",
                },
            ]
        )
        return verdicts

    def test_failures_come_back_worst_first(self):
        failed = failures(self.panel())
        assert [verdict.name for verdict in failed] == ["ames"]

    def test_narrowest_ignores_failures_and_unscaled_checks(self):
        tightest = narrowest(self.panel())
        assert tightest.name == "cyp3a4"

    def test_narrowest_is_none_without_a_scaled_pass(self):
        verdicts, _ = evaluate_criteria([{"name": "pains", "passed": True}])
        assert narrowest(verdicts) is None

    def test_render_marks_the_failures(self):
        text = render(self.panel())
        assert "[FAIL] ames" in text
        assert "[ok  ] cyp3a4" in text
