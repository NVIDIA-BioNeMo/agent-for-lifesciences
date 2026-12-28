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

"""Tests for the plan_synthesis tool.

The service is stubbed throughout -- the real one needs a gigabyte of policy
network, and nothing interesting to this layer lives in the search. What is
interesting is the presentation, and one presentation question matters more
than the rest: an unsolved search must never read as "this molecule cannot be
made". The agent discards candidates on this signal, so the difference between
"we did not find a route" and "there is no route" has to survive all the way
into the text the model sees.
"""

import csv
import io

import pytest

from api.storage import DataStorageService, InMemoryDataArtifactRepository
from api.tools.retrosynthesis import (
    MAX_MOLECULES,
    SERVICE_URL_VAR,
    PlanSynthesisTool,
    retrosynth_enabled,
)


def route(
    smiles: str,
    *,
    solved: bool = True,
    steps: int = 2,
    depth: int = 2,
    blocks: list[tuple[str, bool]] | None = None,
    exhausted: bool = False,
    seconds: float = 3.5,
) -> dict:
    """Build one per-molecule result the way the service emits it."""
    blocks = blocks if blocks is not None else [("CCO", True), ("CCI", True)]
    missing = [entry for entry, stocked in blocks if not stocked]
    return {
        "smiles": smiles,
        "solved": solved,
        "n_routes": 3,
        "n_solved_routes": 1 if solved else 0,
        "search_exhausted": exhausted,
        "search_seconds": seconds,
        "steps": steps if solved or blocks else None,
        "depth": depth if solved or blocks else None,
        "top_route": {
            "solved": solved,
            "steps": steps,
            "depth": depth,
            "score": 0.8,
            "n_building_blocks": len(blocks),
            "n_purchasable": sum(1 for _, stocked in blocks if stocked),
            "building_blocks": [
                {"smiles": entry, "in_stock": stocked} for entry, stocked in blocks
            ],
            "missing_building_blocks": missing,
        },
    }


def response(results: list[dict], failed: list[dict] | None = None) -> dict:
    return {"success": True, "results": results, "failed": failed or []}


@pytest.fixture
def tool():
    """A tool wired to in-memory storage, with no service behind it."""
    instance = PlanSynthesisTool()
    instance.set_storage(
        DataStorageService(repository=InMemoryDataArtifactRepository())
    )
    return instance


def stub_service(tool: PlanSynthesisTool, payload: dict) -> list[dict]:
    """Make the tool's service call return ``payload``, recording the request."""
    seen: list[dict] = []

    async def _call_service(endpoint, method="POST", json_data=None, **kwargs):
        seen.append({"endpoint": endpoint, "json": json_data, **kwargs})
        return payload

    tool._call_service = _call_service  # type: ignore[method-assign]
    return seen


class TestRegistrationGate:
    def test_disabled_without_the_service_url(self, monkeypatch):
        monkeypatch.delenv(SERVICE_URL_VAR, raising=False)
        assert retrosynth_enabled() is False

    def test_blank_service_url_is_still_disabled(self, monkeypatch):
        # An empty value in a compose file is how "I did not configure this"
        # usually arrives, and it must not read as opted in.
        monkeypatch.setenv(SERVICE_URL_VAR, "   ")
        assert retrosynth_enabled() is False

    def test_enabled_when_the_operator_points_at_a_service(self, monkeypatch):
        monkeypatch.setenv(SERVICE_URL_VAR, "http://retrosynth:8000")
        assert retrosynth_enabled() is True


class TestInputHandling:
    @pytest.mark.asyncio
    async def test_no_input_is_an_error(self, tool):
        result = await tool.execute({})
        assert result.content_type.name == "ERROR" or "Nothing to plan" in result.data

    @pytest.mark.asyncio
    async def test_oversized_batch_names_the_cheaper_filter(self, tool):
        result = await tool.execute(
            {"smiles": [f"C{'C' * index}" for index in range(MAX_MOLECULES + 1)]}
        )
        assert f"exceeds the {MAX_MOLECULES} per call" in result.data
        # The advice has to be actionable: gate first, plan the survivors.
        assert "molecule_gates" in result.data

    @pytest.mark.asyncio
    async def test_duplicates_are_planned_once(self, tool):
        seen = stub_service(tool, response([route("CCO")]))
        await tool.execute({"smiles": ["CCO", "CCO", " CCO "]})
        assert seen[0]["json"]["smiles"] == ["CCO"]

    @pytest.mark.asyncio
    async def test_a_single_string_is_accepted_for_a_list_field(self, tool):
        seen = stub_service(tool, response([route("CCO")]))
        await tool.execute({"smiles": "CCO"})
        assert seen[0]["json"]["smiles"] == ["CCO"]

    @pytest.mark.asyncio
    async def test_time_limit_is_forwarded(self, tool):
        seen = stub_service(tool, response([route("CCO")]))
        await tool.execute({"smiles": ["CCO"], "time_limit_s": 45})
        assert seen[0]["json"]["time_limit_s"] == 45.0

    @pytest.mark.asyncio
    async def test_nonsense_time_limit_is_simply_not_sent(self, tool):
        # The service has its own default; forwarding a bool would make it
        # 1 second, which looks like a deliberate budget.
        seen = stub_service(tool, response([route("CCO")]))
        await tool.execute({"smiles": ["CCO"], "time_limit_s": True})
        assert "time_limit_s" not in seen[0]["json"]

    @pytest.mark.asyncio
    async def test_smiles_refs_are_resolved(self, tool):
        ref = await tool._storage.store(
            data_type="smiles", content=b"CCO\nCCN\n", metadata={}
        )
        seen = stub_service(tool, response([route("CCO"), route("CCN")]))
        await tool.execute({"smiles_refs": [ref]})
        assert seen[0]["json"]["smiles"] == ["CCO", "CCN"]

    @pytest.mark.asyncio
    async def test_unknown_reference_is_reported_not_skipped(self, tool):
        result = await tool.execute({"smiles_refs": ["smiles_doesnotexist"]})
        assert "smiles_doesnotexist" in result.data


class TestUnsolvedIsNotUnmakeable:
    """The distinction this whole tool turns on."""

    @pytest.mark.asyncio
    async def test_timeout_is_labelled_as_a_search_limit(self, tool):
        stub_service(
            tool,
            response([route("c1ccccc1", solved=False, blocks=[], exhausted=True)]),
        )
        result = await tool.execute({"smiles": ["c1ccccc1", "CCO"]})
        assert "limit of the search, not a verdict" in result.data
        assert "do not report these as unmakeable" in result.data
        assert "time_limit_s" in result.data

    @pytest.mark.asyncio
    async def test_completed_search_is_still_hedged(self, tool):
        stub_service(
            tool,
            response(
                [
                    route("CCO"),
                    route("c1ccccc1", solved=False, blocks=[("X", False)]),
                ]
            ),
        )
        result = await tool.execute({"smiles": ["CCO", "c1ccccc1"]})
        # Stronger evidence, but still not a claim about the chemistry.
        assert "stronger evidence" in result.data
        assert "not that" in result.data

    @pytest.mark.asyncio
    async def test_timeout_shows_as_its_own_verdict_in_the_table(self, tool):
        stub_service(
            tool,
            response(
                [
                    route("CCO"),
                    route("c1ccccc1", solved=False, blocks=[], exhausted=True),
                ]
            ),
        )
        result = await tool.execute({"smiles": ["CCO", "c1ccccc1"]})
        # Not "no": a reader scanning the column must see the difference.
        assert "timeout" in result.data

    @pytest.mark.asyncio
    async def test_no_timeout_note_when_everything_solved(self, tool):
        stub_service(tool, response([route("CCO"), route("CCN")]))
        result = await tool.execute({"smiles": ["CCO", "CCN"]})
        assert "limit of the search" not in result.data
        assert "2 of 2 molecule(s) have a route" in result.data


class TestRendering:
    @pytest.mark.asyncio
    async def test_single_molecule_lists_the_starting_materials(self, tool):
        stub_service(
            tool,
            response([route("CCOc1ccccc1", blocks=[("Oc1ccccc1", True), ("CCI", True)])]),
        )
        result = await tool.execute({"smiles": ["CCOc1ccccc1"]})
        assert "Route found: 2 step(s)" in result.data
        assert "Oc1ccccc1" in result.data
        assert "CCI" in result.data

    @pytest.mark.asyncio
    async def test_single_unsolved_names_what_is_missing(self, tool):
        stub_service(
            tool,
            response(
                [route("X", solved=False, blocks=[("buyable", True), ("exotic", False)])]
            ),
        )
        result = await tool.execute({"smiles": ["X"]})
        assert "No route to purchasable starting materials" in result.data
        assert "exotic" in result.data

    @pytest.mark.asyncio
    async def test_table_explains_steps_versus_linear(self, tool):
        stub_service(tool, response([route("CCO"), route("CCN")]))
        result = await tool.execute({"smiles": ["CCO", "CCN"]})
        assert "longest chain" in result.data

    @pytest.mark.asyncio
    async def test_failed_molecules_are_named(self, tool):
        stub_service(
            tool,
            response([route("CCO")], failed=[{"smiles": "BAD", "error": "unparseable"}]),
        )
        result = await tool.execute({"smiles": ["CCO", "BAD"]})
        assert "could not be searched" in result.data
        assert "BAD" in result.data


class TestCsvArtifact:
    @pytest.mark.asyncio
    async def test_csv_has_the_documented_columns(self, tool):
        stub_service(tool, response([route("CCO")]))
        result = await tool.execute({"smiles": ["CCO"]})

        ref = result.metadata["csv_ref"]
        raw = (await tool._storage.retrieve(ref)).decode("utf-8")
        rows = list(csv.DictReader(io.StringIO(raw)))

        # Exactly the names the response tells the model to index by.
        assert list(rows[0]) == [
            "smiles",
            "solved",
            "steps",
            "linear_steps",
            "n_building_blocks",
            "n_purchasable",
            "search_exhausted",
            "building_blocks",
        ]
        assert ref in result.data

    @pytest.mark.asyncio
    async def test_building_blocks_stay_in_one_cell(self, tool):
        # The sandbox reader splits rows on commas by hand, so a comma-joined
        # list would silently become extra columns and shift every field
        # after it.
        stub_service(
            tool, response([route("CCO", blocks=[("CCO", True), ("CCI", True)])])
        )
        result = await tool.execute({"smiles": ["CCO"]})
        raw = (await tool._storage.retrieve(result.metadata["csv_ref"])).decode("utf-8")
        assert "CCO|CCI" in raw

    @pytest.mark.asyncio
    async def test_csv_uses_unix_line_endings(self, tool):
        stub_service(tool, response([route("CCO")]))
        result = await tool.execute({"smiles": ["CCO"]})
        raw = (await tool._storage.retrieve(result.metadata["csv_ref"])).decode("utf-8")
        assert "\r\n" not in raw

    @pytest.mark.asyncio
    async def test_absent_step_count_is_blank_not_the_word_none(self, tool):
        unsolved = route("X", solved=False, blocks=[])
        unsolved["steps"] = None
        unsolved["depth"] = None
        stub_service(tool, response([unsolved]))
        result = await tool.execute({"smiles": ["X"]})
        raw = (await tool._storage.retrieve(result.metadata["csv_ref"])).decode("utf-8")
        assert "None" not in raw

    @pytest.mark.asyncio
    async def test_unsolved_rows_carry_no_step_count(self, tool):
        # Against the live service, cubane came back unsolved with a best
        # partial route of zero reactions. Writing that 0 would make "sort by
        # steps ascending" -- the obvious use of this file -- rank the
        # molecules with no route at all as the easiest to make.
        unsolved = route("C12C3C4C1C5C2C3C45", solved=False, blocks=[("X", False)])
        unsolved["steps"] = 0
        unsolved["depth"] = 0
        stub_service(tool, response([route("CCO"), unsolved]))
        result = await tool.execute({"smiles": ["CCO", "C12C3C4C1C5C2C3C45"]})

        raw = (await tool._storage.retrieve(result.metadata["csv_ref"])).decode("utf-8")
        rows = {row["smiles"]: row for row in csv.DictReader(io.StringIO(raw))}
        assert rows["C12C3C4C1C5C2C3C45"]["steps"] == ""
        assert rows["C12C3C4C1C5C2C3C45"]["linear_steps"] == ""
        # The solved one still reports its counts.
        assert rows["CCO"]["steps"] == "2"

    @pytest.mark.asyncio
    async def test_metadata_carries_the_routes(self, tool):
        stub_service(tool, response([route("CCO"), route("CCN", solved=False)]))
        result = await tool.execute({"smiles": ["CCO", "CCN"]})
        assert result.metadata["num_molecules"] == 2
        assert result.metadata["num_solved"] == 1
        assert result.metadata["routes"]["CCO"]["solved"] is True


class TestServiceFailures:
    @pytest.mark.asyncio
    async def test_unreachable_service_points_at_the_models(self, tool):
        async def _boom(*args, **kwargs):
            raise ConnectionError("connection refused")

        tool._call_service = _boom  # type: ignore[method-assign]
        result = await tool.execute({"smiles": ["CCO"]})
        assert "docs/retrosynthesis.md" in result.data

    @pytest.mark.asyncio
    async def test_domain_failure_is_surfaced(self, tool):
        stub_service(tool, {"success": False, "error": "models not installed"})
        result = await tool.execute({"smiles": ["CCO"]})
        assert "models not installed" in result.data

    @pytest.mark.asyncio
    async def test_empty_results_is_an_error_not_an_empty_table(self, tool):
        stub_service(tool, response([]))
        result = await tool.execute({"smiles": ["CCO"]})
        assert "planned none of the molecules" in result.data


class TestSchema:
    def test_schema_warns_against_reading_a_timeout_as_a_verdict(self):
        description = PlanSynthesisTool().get_schema()["function"]["description"]
        assert "NOT the same as the molecule being unmakeable" in description

    def test_schema_distinguishes_itself_from_the_sa_score(self):
        # Without this the model has two synthesizability signals and no idea
        # why it would call the slow one.
        description = PlanSynthesisTool().get_schema()["function"]["description"]
        assert "SA score" in description

    def test_batch_argument_is_the_smiles_list(self):
        assert PlanSynthesisTool().batch_argument == "smiles"
