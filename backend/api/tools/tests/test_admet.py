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

"""Tests for the admet_predict tool.

The service is stubbed throughout -- loading the real ensemble takes tens of
seconds and a GPU-sized image, and none of what is interesting here lives in the
model. What is interesting is the presentation: a table the model can compare
analogues in, a CSV it can rank in python_execute, and enough labelling that a
number cannot be read in the wrong direction. Plus the two ways a batch call goes
subtly wrong -- an unparseable SMILES silently dropped, and duplicates padding
the table.
"""

import csv
import io

import pytest

from api.storage import DataStorageService, InMemoryDataArtifactRepository
from api.tools import budget
from api.tools.admet import MAX_MOLECULES, MAX_RENDERED_ROWS, AdmetPredictTool
from api.tools.base import ContentType

PROPERTY_INFO = [
    {
        "name": "hERG",
        "known": True,
        "label": "hERG blocking",
        "abbrev": "hERG",
        "category": "Toxicity",
        "task_type": "classification",
        "units": "",
        "direction": "lower",
        "note": "Cardiac liability.",
    },
    {
        "name": "BBB_Martins",
        "known": True,
        "label": "Blood-brain barrier penetration",
        "abbrev": "BBB",
        "category": "Distribution",
        "task_type": "classification",
        "units": "",
        "direction": "context",
        "note": "Required for a CNS target.",
    },
    {
        "name": "PPBR_AZ",
        "known": True,
        "label": "Plasma protein binding rate",
        "abbrev": "PPBR",
        "category": "Distribution",
        "task_type": "regression",
        "units": "%",
        "direction": "context",
        "note": "",
    },
]


def response(
    smiles: list[str],
    invalid: list[str] | None = None,
    unknown: list[str] | None = None,
    percentiles: dict[str, float] | None = None,
) -> dict:
    """Build a successful service response for the given molecules."""
    return {
        "success": True,
        "results": [
            {
                "smiles": entry,
                "properties": {
                    "hERG": 0.1 + index / 100,
                    "BBB_Martins": 0.5,
                    "PPBR_AZ": 90.0 + index,
                },
                "percentiles": percentiles or {},
            }
            for index, entry in enumerate(smiles)
        ],
        "invalid_smiles": invalid or [],
        "property_info": PROPERTY_INFO,
        "unknown_properties": unknown or [],
        "error": None,
    }


@pytest.fixture
def storage():
    return DataStorageService(repository=InMemoryDataArtifactRepository())


@pytest.fixture
def tool(storage):
    instance = AdmetPredictTool()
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


class TestInputHandling:
    @pytest.mark.asyncio
    async def test_requires_some_molecules(self, tool):
        result = await tool.execute({})
        assert result.content_type == ContentType.ERROR
        assert "smiles_refs" in result.data

    @pytest.mark.asyncio
    async def test_scores_inline_smiles(self, tool):
        calls: list = []
        stub(tool, response(["CCO"]), calls)

        result = await tool.execute({"smiles": ["CCO"]})

        assert result.content_type == ContentType.TEXT
        assert calls[0]["smiles"] == ["CCO"]

    @pytest.mark.asyncio
    async def test_accepts_a_bare_string_where_a_list_is_declared(self, tool):
        # Models pass a scalar for an array field often enough that rejecting it
        # would cost a turn to no purpose.
        calls: list = []
        stub(tool, response(["CCO"]), calls)

        await tool.execute({"smiles": "CCO"})

        assert calls[0]["smiles"] == ["CCO"]

    @pytest.mark.asyncio
    async def test_reads_a_stored_reference(self, tool, storage):
        ref = await storage.store("smiles", b"CCO\n")
        calls: list = []
        stub(tool, response(["CCO"]), calls)

        result = await tool.execute({"smiles_refs": [ref]})

        assert calls[0]["smiles"] == ["CCO"]
        assert result.metadata["smiles_origin"] == {"CCO": ref}

    @pytest.mark.asyncio
    async def test_reads_a_multi_line_reference_as_many_molecules(
        self, tool, storage
    ):
        ref = await storage.store("smiles", b"CCO\nCCC\n\nc1ccccc1\n")
        calls: list = []
        stub(tool, response(["CCO", "CCC", "c1ccccc1"]), calls)

        await tool.execute({"smiles_refs": [ref]})

        assert calls[0]["smiles"] == ["CCO", "CCC", "c1ccccc1"]

    @pytest.mark.asyncio
    async def test_tolerates_the_smi_name_column(self, tool, storage):
        ref = await storage.store("smiles", b"CCO ethanol\nCCC\tpropane\n")
        calls: list = []
        stub(tool, response(["CCO", "CCC"]), calls)

        await tool.execute({"smiles_refs": [ref]})

        assert calls[0]["smiles"] == ["CCO", "CCC"]

    @pytest.mark.asyncio
    async def test_deduplicates_across_both_input_forms(self, tool, storage):
        ref = await storage.store("smiles", b"CCO\nCCC\n")
        calls: list = []
        stub(tool, response(["CCO", "CCC"]), calls)

        await tool.execute({"smiles": ["CCO"], "smiles_refs": [ref]})

        assert calls[0]["smiles"] == ["CCO", "CCC"]

    @pytest.mark.asyncio
    async def test_rejects_an_unknown_reference(self, tool):
        stub(tool, response(["CCO"]))

        result = await tool.execute({"smiles_refs": ["smiles_deadbeef"]})

        assert result.content_type == ContentType.ERROR
        assert "smiles_deadbeef" in result.data

    @pytest.mark.asyncio
    async def test_rejects_a_malformed_reference(self, tool):
        stub(tool, response(["CCO"]))

        result = await tool.execute({"smiles_refs": ["not-a-reference"]})

        assert result.content_type == ContentType.ERROR

    @pytest.mark.asyncio
    async def test_refuses_an_oversized_batch_before_calling_the_service(self, tool):
        calls: list = []
        stub(tool, response(["CCO"]), calls)

        result = await tool.execute(
            {"smiles": [f"C{'C' * index}O" for index in range(MAX_MOLECULES + 5)]}
        )

        assert result.content_type == ContentType.ERROR
        assert str(MAX_MOLECULES) in result.data
        assert calls == []

    @pytest.mark.asyncio
    async def test_refuses_references_without_storage(self, tool):
        tool._storage = None
        result = await tool.execute({"smiles_refs": ["smiles_abc12345"]})
        assert result.content_type == ContentType.ERROR
        assert "inline" in result.data

    @pytest.mark.asyncio
    async def test_passes_requested_properties_through(self, tool):
        calls: list = []
        stub(tool, response(["CCO"]), calls)

        await tool.execute({"smiles": ["CCO"], "properties": ["herg", "bbb"]})

        assert calls[0]["properties"] == ["herg", "bbb"]

    @pytest.mark.asyncio
    async def test_omits_properties_when_not_requested(self, tool):
        calls: list = []
        stub(tool, response(["CCO"]), calls)

        await tool.execute({"smiles": ["CCO"]})

        assert "properties" not in calls[0]


class TestSingleMoleculeRendering:
    @pytest.mark.asyncio
    async def test_labels_each_property_and_its_direction(self, tool):
        stub(tool, response(["CCO"]))

        result = await tool.execute({"smiles": ["CCO"]})

        assert "hERG blocking" in result.data
        assert "lower is better" in result.data
        # A context-dependent property must not be given a direction.
        bbb_line = next(
            line for line in result.data.splitlines() if "Blood-brain" in line
        )
        assert "better" not in bbb_line

    @pytest.mark.asyncio
    async def test_shows_units_for_a_regression_property(self, tool):
        stub(tool, response(["CCO"]))
        result = await tool.execute({"smiles": ["CCO"]})
        assert "%" in result.data

    @pytest.mark.asyncio
    async def test_reports_drugbank_percentiles_when_present(self, tool):
        stub(tool, response(["CCO"], percentiles={"hERG": 42.0}))
        result = await tool.execute({"smiles": ["CCO"]})
        assert "percentile" in result.data


class TestBatchRendering:
    @pytest.mark.asyncio
    async def test_renders_a_table_with_abbreviated_headers(self, tool):
        stub(tool, response(["CCO", "CCC", "c1ccccc1"]))

        result = await tool.execute({"smiles": ["CCO", "CCC", "c1ccccc1"]})

        assert "molecule" in result.data
        assert "hERG" in result.data
        assert "PPBR" in result.data
        assert "c1ccccc1" in result.data

    @pytest.mark.asyncio
    async def test_a_table_carries_a_legend_expanding_every_header(self, tool):
        stub(tool, response(["CCO", "CCC"]))

        result = await tool.execute({"smiles": ["CCO", "CCC"]})

        assert "Legend:" in result.data
        assert "Plasma protein binding rate" in result.data
        assert "depends on the programme" in result.data

    @pytest.mark.asyncio
    async def test_truncates_the_rendered_table_but_not_the_csv(self, tool, storage):
        smiles = [f"C{'C' * index}O" for index in range(MAX_RENDERED_ROWS + 8)]
        stub(tool, response(smiles))

        result = await tool.execute({"smiles": smiles})

        assert str(len(smiles)) in result.data
        assert "python_execute" in result.data
        stored = (await storage.retrieve(result.metadata["csv_ref"])).decode()
        assert len(stored.strip().splitlines()) == len(smiles) + 1

    @pytest.mark.asyncio
    async def test_long_smiles_are_truncated_in_the_table_only(self, tool, storage):
        long_smiles = "C" * 120
        stub(tool, response([long_smiles, "CCO"]))

        result = await tool.execute({"smiles": [long_smiles, "CCO"]})

        assert long_smiles not in result.data
        stored = (await storage.retrieve(result.metadata["csv_ref"])).decode()
        assert long_smiles in stored


class TestResultsCsv:
    @pytest.mark.asyncio
    async def test_stores_one_row_per_molecule_with_a_header(self, tool, storage):
        stub(tool, response(["CCO", "CCC"]))

        result = await tool.execute({"smiles": ["CCO", "CCC"]})

        ref = result.metadata["csv_ref"]
        assert ref.startswith("csv_")
        rows = list(csv.reader(io.StringIO((await storage.retrieve(ref)).decode())))
        assert rows[0] == ["smiles", "hERG", "BBB_Martins", "PPBR_AZ"]
        assert [row[0] for row in rows[1:]] == ["CCO", "CCC"]

    @pytest.mark.asyncio
    async def test_the_reference_is_offered_to_the_model(self, tool):
        stub(tool, response(["CCO", "CCC"]))
        result = await tool.execute({"smiles": ["CCO", "CCC"]})
        assert result.metadata["csv_ref"] in result.data

    @pytest.mark.asyncio
    async def test_predictions_still_render_without_storage(self, tool):
        # Storage is unavailable in some training paths; losing the CSV must not
        # lose the answer.
        tool._storage = None
        stub(tool, response(["CCO", "CCC"]))

        result = await tool.execute({"smiles": ["CCO", "CCC"]})

        assert result.content_type == ContentType.TEXT
        assert "hERG" in result.data
        assert "csv_ref" not in result.metadata


class TestPartialAndFailedResults:
    @pytest.mark.asyncio
    async def test_names_the_smiles_the_service_could_not_parse(self, tool):
        stub(tool, response(["CCO"], invalid=["not-a-molecule"]))

        result = await tool.execute({"smiles": ["CCO", "not-a-molecule"]})

        assert "not-a-molecule" in result.data
        assert result.metadata["invalid_smiles"] == ["not-a-molecule"]

    @pytest.mark.asyncio
    async def test_summarizes_a_long_list_of_invalid_smiles(self, tool):
        invalid = [f"junk{index}" for index in range(9)]
        stub(tool, response(["CCO"], invalid=invalid))

        result = await tool.execute({"smiles": ["CCO", *invalid]})

        assert "9 SMILES could not be parsed" in result.data
        assert "and 4 more" in result.data

    @pytest.mark.asyncio
    async def test_reports_ignored_property_names(self, tool):
        stub(tool, response(["CCO"], unknown=["frobnicity"]))

        result = await tool.execute(
            {"smiles": ["CCO"], "properties": ["herg", "frobnicity"]}
        )

        assert "frobnicity" in result.data

    @pytest.mark.asyncio
    async def test_surfaces_a_service_level_failure(self, tool):
        stub(
            tool,
            {
                "success": False,
                "error": "ADMET-AI model weights were not found",
                "unknown_properties": [],
            },
        )

        result = await tool.execute({"smiles": ["CCO"]})

        assert result.content_type == ContentType.ERROR
        assert "weights were not found" in result.data

    @pytest.mark.asyncio
    async def test_a_failure_lists_the_names_it_did_not_recognize(self, tool):
        stub(
            tool,
            {
                "success": False,
                "error": "None of the requested properties are known",
                "unknown_properties": ["frobnicity"],
            },
        )

        result = await tool.execute(
            {"smiles": ["CCO"], "properties": ["frobnicity"]}
        )

        assert "frobnicity" in result.data

    @pytest.mark.asyncio
    async def test_an_unreachable_service_says_it_may_be_warming_up(self, tool):
        stub(tool, RuntimeError("connection refused"))

        result = await tool.execute({"smiles": ["CCO"]})

        assert result.content_type == ContentType.ERROR
        assert "warming up" in result.data

    @pytest.mark.asyncio
    async def test_an_empty_result_set_is_an_error_not_an_empty_table(self, tool):
        stub(
            tool,
            {
                "success": True,
                "results": [],
                "invalid_smiles": ["junk"],
                "property_info": PROPERTY_INFO,
                "unknown_properties": [],
            },
        )

        result = await tool.execute({"smiles": ["junk"]})

        assert result.content_type == ContentType.ERROR
        assert "junk" in result.data


class TestMetadata:
    @pytest.mark.asyncio
    async def test_carries_the_numbers_for_the_findings_ledger(self, tool):
        stub(tool, response(["CCO", "CCC"]))

        result = await tool.execute({"smiles": ["CCO", "CCC"]})

        assert result.metadata["num_molecules"] == 2
        assert result.metadata["properties"] == [
            "hERG",
            "BBB_Martins",
            "PPBR_AZ",
        ]
        assert result.metadata["predictions"]["CCO"]["hERG"] == pytest.approx(0.1)


@pytest.mark.asyncio
class TestTheScreenNote:
    """How big the screen is, not how big this call was.

    The old rule fired only below twenty molecules in one call, which is why
    batches of twenty to forty passed silently -- against several hundred
    enumerated analogues, repeated four times, and then a conclusion that the
    task was infeasible with two thirds of the oracle budget unspent.
    """

    @pytest.fixture
    def ledger(self, monkeypatch):
        def configure(distinct: int):
            async def fake_load():
                return [{"smiles": f"C{index}"} for index in range(distinct)]

            monkeypatch.setattr(
                "api.tools.candidates.load_candidates", fake_load
            )

        return configure

    @pytest.fixture
    def calls_left(self, monkeypatch):
        def configure(remaining: int):
            async def fake_state(_session_id, _tool_name):
                return budget.Verdict(
                    allowed=True,
                    state=budget.BudgetState(
                        tool_name="admet_predict", limit=15, used=15 - remaining
                    ),
                )

            monkeypatch.setattr(budget, "current_state", fake_state)

        return configure

    async def test_a_respectable_batch_on_a_small_screen_is_still_flagged(
        self, tool, ledger
    ):
        # 30 molecules is not a "small batch", and a 30-molecule screen is still
        # too small to contain an answer.
        ledger(30)
        stub(tool, response([f"C{i}" for i in range(30)]))

        result = await tool.execute({"smiles": [f"C{i}" for i in range(30)]})

        assert "too small to contain an answer" in result.data

    async def test_the_cumulative_count_is_what_is_reported(self, tool, ledger):
        # Four calls of twenty-five is the shape that used to pass silently.
        ledger(75)
        stub(tool, response([f"C{i}" for i in range(25)]))

        result = await tool.execute({"smiles": [f"C{i}" for i in range(25)]})

        assert "75 distinct molecules this session" in result.data

    async def test_a_full_batch_on_a_full_screen_is_silent(self, tool, ledger):
        ledger(250)
        stub(tool, response([f"C{i}" for i in range(30)]))

        result = await tool.execute({"smiles": [f"C{i}" for i in range(30)]})

        assert "too small" not in result.data
        assert "for the same cost" not in result.data

    async def test_a_handful_is_still_told_so(self, tool, ledger):
        ledger(250)
        stub(tool, response(["CCO", "CCC"]))

        result = await tool.execute({"smiles": ["CCO", "CCC"]})

        assert "Scored 2 molecule(s) here" in result.data
        assert "for the same cost" in result.data

    async def test_the_note_names_the_remaining_budget(
        self, tool, ledger, calls_left
    ):
        ledger(10)
        calls_left(11)
        stub(tool, response(["CCO"]))

        result = await tool.execute({"smiles": ["CCO"]})

        assert "11 call(s) of this oracle left" in result.data

    async def test_an_unreadable_ledger_falls_back_to_this_call(
        self, tool, monkeypatch
    ):
        async def boom():
            raise RuntimeError("no ledger here")

        monkeypatch.setattr("api.tools.candidates.load_candidates", boom)
        stub(tool, response(["CCO"]))

        result = await tool.execute({"smiles": ["CCO"]})

        assert result.content_type is ContentType.TEXT
        assert "Scored 1 molecule(s) here" in result.data


class TestValuePrecision:
    """Three significant figures lost a task; six is what the table needs.

    A brief is scored on whether a property moved by at least a stated amount,
    and the agent computes that movement from this table. Rounded to three
    figures, an Ames value of 0.348979 against a baseline of 0.4488 reads as an
    improvement of exactly 0.100 against a 0.1 threshold -- and the real figure,
    0.0998, is the one the grader used to fail it.
    """

    def test_a_value_keeps_six_significant_figures(self):
        assert AdmetPredictTool._format_value(0.3489790052175522) == "0.348979"

    def test_the_difference_that_was_lost_is_now_visible(self):
        candidate = float(AdmetPredictTool._format_value(0.3489790052175522))
        assert 0.4488 - candidate < 0.1

    def test_large_and_tiny_values_stay_readable(self):
        assert AdmetPredictTool._format_value(0.00001234) == "1.234e-05"
        assert AdmetPredictTool._format_value(1234567.0) == "1.235e+06"
        assert AdmetPredictTool._format_value(46.30699) == "46.307"

    def test_a_missing_value_is_a_dash(self):
        assert AdmetPredictTool._format_value(None) == "-"
        assert AdmetPredictTool._format_value("") == "-"


class TestBaselineDeltas:
    """What a brief actually sets thresholds on."""

    @pytest.mark.asyncio
    async def test_a_batch_gets_a_change_table(self, tool):
        stub(tool, response(["CCO", "CCC"]))

        result = await tool.execute(
            {"smiles": ["CCO", "CCC"], "baselines": {"hERG": 0.2}}
        )

        assert "Change from baseline" in result.data
        # 0.1 - 0.2 and 0.11 - 0.2, at full precision.
        assert "-0.1" in result.data
        assert "-0.09" in result.data

    @pytest.mark.asyncio
    async def test_one_molecule_gets_a_change_list(self, tool):
        stub(tool, response(["CCO"]))

        result = await tool.execute({"smiles": ["CCO"], "baselines": {"hERG": 0.2}})

        assert "Change from baseline" in result.data
        assert "hERG blocking: 0.1 vs 0.2 (-0.1)" in result.data

    @pytest.mark.asyncio
    async def test_the_change_table_warns_about_direction(self, tool):
        stub(tool, response(["CCO", "CCC"]))
        result = await tool.execute(
            {"smiles": ["CCO", "CCC"], "baselines": {"hERG": 0.2}}
        )
        assert "permits any decrease" in result.data

    @pytest.mark.asyncio
    async def test_no_baselines_means_no_change_table(self, tool):
        stub(tool, response(["CCO", "CCC"]))
        result = await tool.execute({"smiles": ["CCO", "CCC"]})
        assert "Change from baseline" not in result.data

    @pytest.mark.asyncio
    async def test_an_unmatched_baseline_is_reported_not_dropped(self, tool):
        stub(tool, response(["CCO"]))

        result = await tool.execute(
            {"smiles": ["CCO"], "baselines": {"hERG": 0.2, "qed": 0.8}}
        )

        assert "No column matched these baselines" in result.data
        assert "qed" in result.data

    @pytest.mark.asyncio
    async def test_a_non_object_baseline_is_refused(self, tool):
        stub(tool, response(["CCO"]))
        result = await tool.execute({"smiles": ["CCO"], "baselines": [0.2]})
        assert result.content_type is ContentType.ERROR

    def test_brief_style_names_match_the_result_columns(self):
        # A brief says "herg" and "ppb"; the ensemble says "hERG" and "PPBR_AZ".
        matched, unmatched = AdmetPredictTool._match_baselines(
            {"herg": 0.4, "ppb": 95.0, "bbb": 0.9},
            ["hERG", "PPBR_AZ", "BBB_Martins"],
        )
        assert matched == {"hERG": 0.4, "PPBR_AZ": 95.0, "BBB_Martins": 0.9}
        assert unmatched == []

    def test_an_ambiguous_prefix_is_not_guessed(self):
        matched, unmatched = AdmetPredictTool._match_baselines(
            {"clearance": 39.0},
            ["Clearance_Hepatocyte_AZ", "Clearance_Microsome_AZ"],
        )
        assert matched == {}
        assert unmatched == ["clearance"]

    def test_a_non_numeric_baseline_is_reported(self):
        matched, unmatched = AdmetPredictTool._match_baselines(
            {"hERG": "low"}, ["hERG"]
        )
        assert matched == {}
        assert unmatched == ["hERG"]


class TestSchema:
    def test_declares_no_required_arguments(self):
        # Either input form is sufficient, so requiring one would reject the
        # other; the check is in execute() instead.
        schema = AdmetPredictTool().get_schema()["function"]
        assert schema["parameters"].get("required", []) == []

    def test_marks_the_reference_argument_for_the_reference_resolver(self):
        schema = AdmetPredictTool().get_schema()["function"]
        refs = schema["parameters"]["properties"]["smiles_refs"]
        assert refs["x-aevom-reference"] == {"data_type": "smiles"}

    def test_warns_that_predictions_are_not_measurements(self):
        description = AdmetPredictTool().get_schema()["function"]["description"]
        assert "not measurements" in description
