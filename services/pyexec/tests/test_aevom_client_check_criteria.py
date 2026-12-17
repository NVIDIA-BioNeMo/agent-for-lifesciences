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

"""Tests for checking a molecule against what a brief asked for.

The cases are taken from lead-optimization tasks that were lost to the rule
each one exercises. The semantics have to match ``api/criteria.py`` on the
backend, because the agent screens with this and the submission gate decides
with that, and the two disagreeing would be worse than neither existing.
"""

import pytest

from app.aevom_client import AevomClient, AevomError, check_criteria

pytest.importorskip("rdkit", reason="RDKit lives in the base image")


# A carbonic anhydrase lead and the one-atom analogue two sessions submitted.
REFERENCE = "CSc1nc(Cl)c(C#N)c(NCc2ccc(S(N)(=O)=O)cc2)n1"
ANALOGUE = "CSc1nc(C)c(C#N)c(NCc2ccc(S(N)(=O)=O)cc2)n1"


@pytest.fixture
def client():
    return AevomClient(session_token="tok", backend_url="http://backend:8000")


def only(criteria, smiles=ANALOGUE, reference=None):
    report = check_criteria(smiles, criteria, reference=reference)
    assert report["problems"] == [], report["problems"]
    assert len(report["verdicts"]) == 1
    return report["verdicts"][0]


class TestItIsReachableFromSandboxCode:
    """`aevom` is the client instance, so a module function is not enough.

    The nudge that would have caught a retyped reference told the agent to call
    aevom.describe_molecule(s), which raised AttributeError until these were
    bound to the class.
    """

    def test_check_criteria_is_a_client_attribute(self, client):
        report = client.check_criteria(ANALOGUE, [{"name": "molecular_weight", "max": 600}])
        assert report["passed"]

    def test_describe_molecule_is_a_client_attribute(self, client):
        assert client.describe_molecule(ANALOGUE)["formula"]

    def test_diagnose_smiles_is_a_client_attribute(self, client):
        assert client.diagnose_smiles("CF3")

    def test_unstable_group_is_a_client_attribute(self, client):
        assert client.unstable_group("FOc1ccccc1")


class TestPropertiesItMeasuresItself:
    def test_a_structural_bound_needs_no_value(self):
        verdict = only([{"name": "molecular_weight", "max": 600}])
        assert verdict["passed"]
        assert verdict["value"] == pytest.approx(349.44, abs=0.1)

    def test_similarity_uses_the_fingerprint_a_brief_states(self):
        # Morgan radius 2, 2048 bits -- the one the gate is written against.
        verdict = only(
            [{"name": "tanimoto", "min": 0.7}], reference=REFERENCE
        )
        assert verdict["passed"]
        assert 0.75 < verdict["value"] < 0.85

    def test_similarity_without_a_reference_is_a_problem_not_a_pass(self):
        report = check_criteria(ANALOGUE, [{"name": "tanimoto", "min": 0.7}])
        assert report["problems"]
        assert "reference" in report["problems"][0]
        assert not report["passed"]

    def test_a_retyped_reference_fails_the_similarity_floor(self):
        # smdd_004_CA2_0 searched a constitutional isomer of its reference for
        # a hundred molecules and was scored at 0.5957 believing it had 0.76.
        real = "NS(=O)(=O)c1ccc(NC(=O)Nc2cc(C(F)(F)F)cc(C(F)(F)F)c2)cc1"
        submitted = "NS(=O)(=O)c1ccc(NC(=O)Nc2ccc(Cl)cc2C(F)(F)F)cc1"
        verdict = only([{"name": "tanimoto", "min": 0.7}], submitted, real)
        assert not verdict["passed"]

    def test_the_filter_catalogues_are_computed(self):
        report = check_criteria(ANALOGUE, [{"name": "pains"}, {"name": "brenk"}])
        assert report["problems"] == []
        assert all(v["kind"] == "check" for v in report["verdicts"])

    def test_an_alert_is_reported_as_a_failure(self):
        # A nitrogen mustard trips Brenk.
        report = check_criteria("ClCCN(CCCl)c1ccccc1", [{"name": "brenk"}])
        assert report["failures"] == ["brenk"]

    def test_sa_score_is_measured(self):
        verdict = only([{"name": "sa_score", "max": 4.5}])
        assert verdict["passed"]

    def test_an_oracle_property_still_needs_its_value(self):
        report = check_criteria(ANALOGUE, [{"name": "herg", "max": 0.5}])
        assert report["problems"]
        assert "oracle" in report["problems"][0]


class TestDirectionalTolerances:
    """The misreading that discarded working molecules in six tasks."""

    def test_a_decrease_tolerance_permits_any_increase(self):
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
        assert verdict["passed"]

    def test_an_increase_tolerance_catches_a_rise(self):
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
        assert not verdict["passed"]

    def test_change_is_two_sided_and_is_the_default(self):
        verdict = only(
            [{"name": "bbb", "value": 0.6665, "baseline": 0.5439, "tolerance": 0.1}]
        )
        assert not verdict["passed"]
        assert "change" in verdict["detail"]


class TestObjectives:
    def test_a_near_miss_is_a_miss(self):
        # smdd_004_BCL6_14, short by 0.0002 on a value that displayed as 0.349.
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
        assert not verdict["passed"]
        assert "0.099821" in verdict["detail"]

    def test_the_wrong_direction_reads_as_a_regression(self):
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
        assert not verdict["passed"]
        assert "-4.6613" in verdict["detail"]


class TestTheReportAsAWhole:
    def spec(self):
        return [
            {"name": "molecular_weight", "max": 600},
            {"name": "tanimoto", "min": 0.7},
            {
                "name": "clearance",
                "value": 41.5955,
                "baseline": 44.2535,
                "threshold": 5.0,
                "direction": "minimize",
            },
        ]

    def test_a_failing_panel_names_the_failure(self):
        report = check_criteria(ANALOGUE, self.spec(), reference=REFERENCE)
        assert report["failures"] == ["clearance"]
        assert not report["passed"]
        assert "[FAIL] clearance" in report["report"]

    def test_narrowest_is_the_tightest_passing_margin(self):
        report = check_criteria(
            ANALOGUE,
            [
                {"name": "molecular_weight", "max": 600},
                {"name": "tanimoto", "min": 0.7},
            ],
            reference=REFERENCE,
        )
        assert report["passed"]
        assert report["narrowest"]["name"] == "tanimoto"

    def test_an_unevaluated_criterion_is_not_a_pass(self):
        report = check_criteria(ANALOGUE, [{"name": "herg", "value": 0.4}])
        assert report["problems"]
        assert not report["passed"]

    def test_the_canonical_smiles_comes_back(self):
        report = check_criteria(ANALOGUE, [{"name": "molecular_weight", "max": 600}])
        assert report["smiles"]


class TestTheReferenceComesFromTheFile:
    """The one error that cost a whole campaign.

    smdd_004_CA2_0 retyped its reference with a trifluoromethyl two ring
    positions out, searched that isomer for a hundred molecules, measured its
    own similarity as 0.7609 against a floor of 0.7, and was scored at 0.5957 --
    while the same chemical edit on the real scaffold scores 0.825.
    """

    class Stored(AevomClient):
        def __init__(self, sdf_smiles):
            super().__init__(session_token="tok", backend_url="http://x")
            self._smiles = sdf_smiles

        def _get_data_type(self, reference):
            return reference.split("_")[0]

        def load_smiles(self, reference):
            return self._smiles

    def test_a_stored_reference_is_read_rather_than_parsed(self, monkeypatch):
        from app import aevom_client

        client = self.Stored(REFERENCE)
        monkeypatch.setattr(aevom_client, "get_client", lambda: client)

        report = check_criteria(
            ANALOGUE, [{"name": "tanimoto", "min": 0.7}], reference="smiles_a1b2c3d4"
        )

        assert report["problems"] == []
        assert report["passed"]

    def test_reference_smiles_canonicalises_what_is_stored(self):
        client = self.Stored("CSc1nc(Cl)c(C#N)c(NCc2ccc(S(N)(=O)=O)cc2)n1")
        assert client.reference_smiles("smiles_a1b2c3d4")

    def test_a_reference_holding_the_wrong_type_is_refused(self):
        client = self.Stored(REFERENCE)
        with pytest.raises(AevomError) as error:
            client.reference_smiles("pdb_a1b2c3d4")
        assert "not a molecule" in str(error.value)


class TestBadInput:
    def test_an_invalid_molecule_names_the_mistake(self):
        with pytest.raises(AevomError) as error:
            check_criteria("CF3", [{"name": "molecular_weight", "max": 600}])
        assert "group formula" in str(error.value)

    def test_an_invalid_reference_is_named_as_the_reference(self):
        with pytest.raises(AevomError) as error:
            check_criteria(ANALOGUE, [{"name": "tanimoto", "min": 0.7}], reference="CF3")
        assert "reference" in str(error.value)

    def test_criteria_must_be_a_list(self):
        with pytest.raises(AevomError):
            check_criteria(ANALOGUE, {"name": "molecular_weight", "max": 600})

    def test_both_a_tolerance_and_a_threshold_is_a_problem(self):
        report = check_criteria(
            ANALOGUE,
            [
                {
                    "name": "affinity",
                    "value": -1.5,
                    "baseline": -1.7,
                    "tolerance": 0.3,
                    "threshold": 0.3,
                }
            ],
        )
        assert report["problems"] and "two requirements" in report["problems"][0]
