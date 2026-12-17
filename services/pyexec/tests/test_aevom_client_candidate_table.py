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

"""Tests for carrying a screen across calls.

The sandbox keeps nothing between `python_execute` calls. The cheap cost of
that is re-running an enumeration to recover a variable; the expensive one is
submitting a known failure while a molecule that satisfied everything sits in a
result the agent can no longer see.
"""

import pytest

from app.aevom_client import AevomClient, AevomError


class FakeClient(AevomClient):
    """A client whose storage is a dict, so the round trip can be tested."""

    def __init__(self):
        super().__init__(session_token="tok", backend_url="http://backend:8000")
        self.stored: dict[str, str] = {}
        self._counter = 0

    def store(self, data_type, content, metadata=None, description=None):
        self._counter += 1
        reference = f"{data_type}_{self._counter:08x}"
        self.stored[reference] = content
        self.descriptions = getattr(self, "descriptions", {})
        self.descriptions[reference] = description
        return reference

    def load_table(self, reference):
        text = self.stored[reference]
        lines = [line for line in text.splitlines() if line.strip()]
        header = lines[0].split(",")
        return [dict(zip(header, line.split(","))) for line in lines[1:]]


@pytest.fixture
def client():
    return FakeClient()


class TestRoundTrip:
    def test_rows_come_back_as_they_went_in(self, client):
        ref = client.remember_candidates(
            [{"smiles": "CCO", "herg": 0.41, "passed": True}]
        )
        rows = client.recall_candidates(ref)
        assert rows == [{"smiles": "CCO", "herg": 0.41, "passed": True}]

    def test_numbers_come_back_as_numbers(self, client):
        # load_table returns strings, which is how a threshold comparison
        # becomes a TypeError several lines away from the cause.
        ref = client.remember_candidates([{"smiles": "CCO", "clearance": 41.5955}])
        row = client.recall_candidates(ref)[0]
        assert isinstance(row["clearance"], float)
        assert row["clearance"] == pytest.approx(41.5955)

    def test_booleans_survive(self, client):
        ref = client.remember_candidates(
            [{"smiles": "CCO", "passed": False}, {"smiles": "CCC", "passed": True}]
        )
        rows = {r["smiles"]: r["passed"] for r in client.recall_candidates(ref)}
        assert rows == {"CCO": False, "CCC": True}

    def test_a_missing_field_is_none_not_an_empty_string(self, client):
        ref = client.remember_candidates(
            [{"smiles": "CCO", "herg": 0.4}, {"smiles": "CCC"}]
        )
        rows = {r["smiles"]: r["herg"] for r in client.recall_candidates(ref)}
        assert rows["CCC"] is None

    def test_full_precision_survives_the_round_trip(self, client):
        # The whole point: 0.348979 must not come back as 0.349.
        ref = client.remember_candidates(
            [{"smiles": "CCO", "ames": 0.3489790052175522}]
        )
        assert client.recall_candidates(ref)[0]["ames"] == pytest.approx(
            0.348979, abs=1e-6
        )

    def test_a_comma_in_a_value_does_not_shift_the_columns(self, client):
        ref = client.remember_candidates(
            [{"smiles": "CCO", "note": "best of 240, by margin", "herg": 0.4}]
        )
        row = client.recall_candidates(ref)[0]
        assert row["herg"] == pytest.approx(0.4)


class TestAccumulating:
    def test_a_later_call_carries_the_earlier_rows(self, client):
        first = client.remember_candidates([{"smiles": "CCO", "herg": 0.4}])
        second = client.remember_candidates(
            [{"smiles": "CCC", "herg": 0.5}], previous=first
        )
        assert {r["smiles"] for r in client.recall_candidates(second)} == {
            "CCO",
            "CCC",
        }

    def test_rescoring_a_molecule_replaces_its_row(self, client):
        first = client.remember_candidates([{"smiles": "CCO", "herg": 0.4}])
        second = client.remember_candidates(
            [{"smiles": "CCO", "herg": 0.9}], previous=first
        )
        rows = client.recall_candidates(second)
        assert len(rows) == 1
        assert rows[0]["herg"] == pytest.approx(0.9)

    def test_new_columns_merge_with_old_ones(self, client):
        first = client.remember_candidates([{"smiles": "CCO", "herg": 0.4}])
        second = client.remember_candidates(
            [{"smiles": "CCO", "affinity": -1.7}], previous=first
        )
        row = client.recall_candidates(second)[0]
        assert row["herg"] == pytest.approx(0.4)
        assert row["affinity"] == pytest.approx(-1.7)


class TestFindability:
    def test_the_table_is_described_so_it_can_be_found_later(self, client):
        ref = client.remember_candidates([{"smiles": "CCO"}])
        assert client.descriptions[ref] == client.CANDIDATE_TABLE_DESCRIPTION

    def test_a_caller_can_name_it_something_else(self, client):
        ref = client.remember_candidates(
            [{"smiles": "CCO"}], description="round 2 survivors"
        )
        assert client.descriptions[ref] == "round 2 survivors"

    def test_smiles_leads_the_columns(self, client):
        ref = client.remember_candidates([{"herg": 0.4, "smiles": "CCO"}])
        assert client.stored[ref].splitlines()[0].startswith("smiles,")


class TestBadInput:
    def test_a_list_of_non_dicts_is_refused(self, client):
        with pytest.raises(AevomError):
            client.remember_candidates(["CCO", "CCC"])

    def test_not_a_list_is_refused(self, client):
        with pytest.raises(AevomError):
            client.remember_candidates({"smiles": "CCO"})

    def test_nothing_to_store_is_refused(self, client):
        with pytest.raises(AevomError):
            client.remember_candidates([])

    def test_rows_without_smiles_are_still_kept(self, client):
        # A row keyed on nothing cannot be merged, but discarding it silently
        # is the failure mode this helper exists to prevent.
        ref = client.remember_candidates([{"note": "pool exhausted"}])
        assert len(client.recall_candidates(ref)) == 1
