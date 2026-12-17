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

"""Tests for the submit_artifact tool.

The behaviour that matters is that a submission is a *verified* claim: pointing
at a reference that does not exist has to fail loudly, because a silently
accepted submission of a typo'd reference looks exactly like a session that
never answered at all.
"""

import json

import pytest

from api.artifacts.submissions import is_submission
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.service import DataStorageService
from api.tools import budget
from api.tools.base import ContentType, _session_id_ctx, _storage_ctx
from api.tools.budget import BudgetState
from api.tools.submit_artifact import MAX_INLINE_CHARS, SubmitArtifactTool


@pytest.fixture
def storage():
    return DataStorageService(repository=InMemoryDataArtifactRepository())


@pytest.fixture
def tool(storage):
    instance = SubmitArtifactTool()
    storage_token = _storage_ctx.set(storage)
    session_token = _session_id_ctx.set("session-under-test")
    yield instance
    _storage_ctx.reset(storage_token)
    _session_id_ctx.reset(session_token)


@pytest.fixture
def budgets(monkeypatch):
    """Set what the submission gate sees as remaining oracle calls.

    Patched rather than driven through Redis: the gate's job is to decide what
    to do with a number, and the counter it comes from is tested elsewhere.
    """

    def configure(**remaining: int):
        states = [
            BudgetState(tool_name=tool, limit=15, used=15 - left)
            for tool, left in remaining.items()
        ]

        async def fake_states(_session_id):
            return states

        monkeypatch.setattr(budget, "get_budget_states", fake_states)

    return configure


async def submission_records(storage):
    listed = await storage.list_artifacts(limit=50)
    return [a for a in listed if is_submission(a.get("metadata"))]


@pytest.mark.asyncio
class TestSubmittingAReference:
    async def test_records_the_submission(self, tool, storage):
        ref = await storage.store("sdf", b"molblock", metadata={})

        result = await tool.execute(
            {"artifact_ref": ref, "label": "analogue 12", "notes": "passes all gates"}
        )

        assert result.content_type is ContentType.TEXT
        assert result.metadata["submitted_ref"] == ref
        assert result.metadata["submitted_data_type"] == "sdf"

        records = await submission_records(storage)
        assert len(records) == 1
        assert records[0]["metadata"]["artifact_ref"] == ref
        assert records[0]["metadata"]["label"] == "analogue 12"
        assert records[0]["metadata"]["notes"] == "passes all gates"
        assert records[0]["metadata"]["session_id"] == "session-under-test"

    async def test_the_record_body_names_the_artifact(self, tool, storage):
        ref = await storage.store("sdf", b"molblock", metadata={})
        result = await tool.execute({"artifact_ref": ref})

        body = json.loads(
            await storage.retrieve(result.metadata["submission_record_ref"])
        )
        assert body["artifact_ref"] == ref
        assert body["data_type"] == "sdf"
        assert body["submitted_at"]

    async def test_an_unknown_reference_is_an_error(self, tool, storage):
        result = await tool.execute({"artifact_ref": "sdf_deadbeef"})
        assert result.content_type is ContentType.ERROR
        assert await submission_records(storage) == []

    async def test_a_malformed_reference_is_an_error(self, tool, storage):
        result = await tool.execute({"artifact_ref": "not-a-reference"})
        assert result.content_type is ContentType.ERROR
        assert await submission_records(storage) == []

    async def test_resubmitting_leaves_both_records_newest_last(self, tool, storage):
        first = await storage.store("sdf", b"one", metadata={})
        second = await storage.store("sdf", b"two", metadata={})

        await tool.execute({"artifact_ref": first})
        await tool.execute({"artifact_ref": second})

        records = await submission_records(storage)
        assert {r["metadata"]["artifact_ref"] for r in records} == {first, second}


@pytest.mark.asyncio
class TestSubmittingInlineContent:
    async def test_stores_the_answer_and_submits_it(self, tool, storage):
        result = await tool.execute(
            {"content": '{"pharmacophore": ["c1ccccc1"]}', "label": "SMARTS answer"}
        )

        assert result.content_type is ContentType.TEXT
        submitted = result.metadata["submitted_ref"]
        assert submitted.startswith("json_")
        assert await storage.retrieve(submitted) == b'{"pharmacophore": ["c1ccccc1"]}'

    async def test_a_declared_type_is_honoured(self, tool, storage):
        result = await tool.execute({"content": "CCO", "data_type": "smiles"})
        assert result.metadata["submitted_ref"].startswith("smiles_")

    async def test_unrecognizable_prose_becomes_text(self, tool, storage):
        result = await tool.execute({"content": "Arg120 and Tyr355 form the pocket"})
        assert result.metadata["submitted_ref"].startswith("text_")

    async def test_an_oversized_inline_answer_is_refused(self, tool, storage):
        result = await tool.execute({"content": "x" * (MAX_INLINE_CHARS + 1)})
        assert result.content_type is ContentType.ERROR
        assert await submission_records(storage) == []

    async def test_a_reference_takes_precedence_over_content(self, tool, storage):
        ref = await storage.store("sdf", b"molblock", metadata={})
        result = await tool.execute({"artifact_ref": ref, "content": "ignored"})
        assert result.metadata["submitted_ref"] == ref


@pytest.mark.asyncio
class TestFailureModes:
    async def test_submitting_nothing_is_an_error(self, tool):
        result = await tool.execute({})
        assert result.content_type is ContentType.ERROR

    async def test_no_storage_is_a_clear_error(self):
        instance = SubmitArtifactTool()
        token = _storage_ctx.set(None)
        try:
            result = await instance.execute({"artifact_ref": "sdf_deadbeef"})
        finally:
            _storage_ctx.reset(token)
        assert result.content_type is ContentType.ERROR
        assert "Storage service not available" in result.data


@pytest.mark.asyncio
class TestTheCriteriaGate:
    """Submitting a molecule you have measured as failing.

    This is the single most common way a lead-optimization task was lost: of
    twenty-three failures, thirteen printed the failing number before calling
    submit. Prose in the tool description did not stop it, so the tool refuses.
    """

    PASSING = [
        {"name": "molecular_weight", "value": 379.4, "max": 600},
        {
            "name": "cyp3a4",
            "value": 0.3042,
            "baseline": 0.4153,
            "threshold": 0.1,
            "direction": "minimize",
        },
        {"name": "pains", "passed": True},
    ]

    FAILING = [
        {"name": "molecular_weight", "value": 379.4, "max": 600},
        {
            "name": "ames",
            "value": 0.3489790052175522,
            "baseline": 0.4488,
            "threshold": 0.1,
            "direction": "minimize",
        },
    ]

    async def test_a_satisfied_panel_submits(self, tool, storage):
        result = await tool.execute({"content": "CCO", "criteria": self.PASSING})

        assert result.content_type is ContentType.TEXT
        assert result.metadata["criteria_checked"] == 3
        assert result.metadata["criteria_failed"] == []
        assert len(await submission_records(storage)) == 1

    async def test_a_satisfied_panel_names_the_tightest_margin(self, tool):
        result = await tool.execute({"content": "CCO", "criteria": self.PASSING})
        assert "least room to spare is cyp3a4" in result.data

    async def test_a_failing_criterion_is_refused(self, tool, storage, budgets):
        budgets(boltz2=3, admet_predict=9)

        result = await tool.execute({"content": "CCO", "criteria": self.FAILING})

        assert result.content_type is ContentType.ERROR
        assert "ames" in result.data
        # The number it failed on, at a precision that shows the shortfall.
        assert "0.099821" in result.data
        assert "12 budgeted oracle call(s) left" in result.data
        assert await submission_records(storage) == []

    async def test_refusal_shows_the_whole_panel(self, tool, budgets):
        budgets(boltz2=3)
        result = await tool.execute({"content": "CCO", "criteria": self.FAILING})
        assert "[FAIL] ames" in result.data
        assert "[ok  ] molecular_weight" in result.data

    async def test_an_unbudgeted_session_is_still_refused(self, tool, budgets):
        budgets()  # no budgets configured at all
        result = await tool.execute({"content": "CCO", "criteria": self.FAILING})
        assert result.content_type is ContentType.ERROR
        assert "no oracle call budget" in result.data

    async def test_an_exhausted_budget_submits_with_the_failure_recorded(
        self, tool, storage, budgets
    ):
        # Nothing is gained by refusing an agent that cannot measure again --
        # that ends the task with no answer at all, which scores worse than a
        # documented near miss.
        budgets(boltz2=0, admet_predict=0)

        result = await tool.execute({"content": "CCO", "criteria": self.FAILING})

        assert result.content_type is ContentType.TEXT
        assert result.metadata["criteria_failed"] == ["ames"]
        assert "because the search is over" in result.data
        assert len(await submission_records(storage)) == 1

    async def test_an_override_submits_and_says_so(self, tool, storage, budgets):
        budgets(boltz2=5)

        result = await tool.execute(
            {
                "content": "CCO",
                "criteria": self.FAILING,
                "submit_despite_failures": True,
                "notes": "closest of 240 screened",
            }
        )

        assert result.content_type is ContentType.TEXT
        assert result.metadata["criteria_failed"] == ["ames"]
        assert len(await submission_records(storage)) == 1

    async def test_an_override_names_the_budget_it_left_unspent(
        self, tool, budgets
    ):
        budgets(boltz2=5, admet_predict=11)

        result = await tool.execute(
            {
                "content": "CCO",
                "criteria": self.FAILING,
                "submit_despite_failures": True,
            }
        )

        assert "16 oracle call(s) were still available" in result.data

    async def test_an_exhausted_override_is_not_lectured(self, tool, budgets):
        budgets(boltz2=0, admet_predict=0)

        result = await tool.execute({"content": "CCO", "criteria": self.FAILING})

        assert "still available" not in result.data

    async def test_the_record_keeps_the_verdicts(self, tool, storage, budgets):
        budgets(boltz2=5)
        result = await tool.execute(
            {
                "content": "CCO",
                "criteria": self.FAILING,
                "submit_despite_failures": True,
            }
        )

        body = json.loads(
            await storage.retrieve(result.metadata["submission_record_ref"])
        )
        recorded = {entry["name"]: entry["passed"] for entry in body["criteria"]}
        assert recorded == {"molecular_weight": True, "ames": False}

    async def test_a_one_sided_tolerance_is_not_a_window(self, tool):
        # The molecule smdd_004_CA2_4 discarded: solubility improved well past
        # the tolerance, which a "decrease tolerance" does not penalise.
        result = await tool.execute(
            {
                "content": "CCO",
                "criteria": [
                    {
                        "name": "solubility",
                        "value": -3.2212,
                        "baseline": -4.0676,
                        "tolerance": 0.5,
                        "direction": "decrease",
                    }
                ],
            }
        )
        assert result.content_type is ContentType.TEXT

    async def test_malformed_criteria_are_refused_rather_than_ignored(
        self, tool, storage
    ):
        result = await tool.execute(
            {"content": "CCO", "criteria": [{"name": "herg", "value": 0.45}]}
        )
        assert result.content_type is ContentType.ERROR
        assert "no requirement" in result.data
        assert await submission_records(storage) == []

    async def test_a_similarity_claim_must_name_what_it_compares_to(
        self, tool, storage
    ):
        # One run retyped its reference with a substituent two ring positions
        # out, measured 0.7609 against a floor of 0.7, and was scored at 0.5957.
        result = await tool.execute(
            {
                "content": "CCO",
                "criteria": [{"name": "tanimoto_similarity", "value": 0.76, "min": 0.7}],
            }
        )

        assert result.content_type is ContentType.ERROR
        assert "reference_ref" in result.data
        assert await submission_records(storage) == []

    async def test_a_named_reference_satisfies_the_anchor(self, tool, storage):
        ref = await storage.store("sdf", b"molblock", metadata={})

        result = await tool.execute(
            {
                "content": "CCO",
                "criteria": [{"name": "tanimoto", "value": 0.76, "min": 0.7}],
                "reference_ref": ref,
            }
        )

        assert result.content_type is ContentType.TEXT

    async def test_a_reference_that_does_not_exist_is_refused(self, tool):
        result = await tool.execute(
            {
                "content": "CCO",
                "criteria": [{"name": "tanimoto", "value": 0.76, "min": 0.7}],
                "reference_ref": "sdf_deadbeef",
            }
        )

        assert result.content_type is ContentType.ERROR
        assert "not an artifact in this session" in result.data

    async def test_criteria_without_similarity_need_no_reference(self, tool):
        result = await tool.execute({"content": "CCO", "criteria": self.PASSING})
        assert result.content_type is ContentType.TEXT

    async def test_a_failing_interaction_similarity_is_refused(self, tool, storage):
        # smdd_003_3KWZ_1 measured 0.70 against a 0.75 bar, reported it as
        # success, and was scored exactly 0.70.
        ref = await storage.store("pdb", b"ATOM", metadata={})

        result = await tool.execute(
            {
                "content": "CC(C)(C)c1nc2ccccc2n1CC(=O)NCC(=O)N",
                "criteria": [
                    {"name": "interaction_similarity", "value": 0.70, "min": 0.75}
                ],
                "reference_ref": ref,
            }
        )

        assert result.content_type is ContentType.ERROR
        assert "interaction_similarity" in result.data
        assert await submission_records(storage) == []

    async def test_an_interaction_similarity_is_anchored_to_the_complex(self, tool):
        # The number compares two binding modes, so the refusal has to talk
        # about poses and the consensus rather than about a retyped SMILES.
        result = await tool.execute(
            {
                "content": "CCO",
                "criteria": [
                    {"name": "interaction_similarity", "value": 0.90, "min": 0.75}
                ],
            }
        )

        assert result.content_type is ContentType.ERROR
        assert "binding mode" in result.data
        assert "consensus" in result.data
        assert "retyped" not in result.data

    async def test_a_passing_interaction_similarity_submits(self, tool, storage):
        ref = await storage.store("pdb", b"ATOM", metadata={})

        result = await tool.execute(
            {
                "content": "CCO",
                "criteria": [
                    {"name": "interaction_similarity", "value": 0.889, "min": 0.75}
                ],
                "reference_ref": ref,
            }
        )

        assert result.content_type is ContentType.TEXT

    async def test_omitting_criteria_says_nothing_was_checked(self, tool):
        result = await tool.execute({"content": "CCO", "data_type": "smiles"})
        assert result.content_type is ContentType.TEXT
        assert "no requirement was checked" in result.data

    async def test_a_structure_submission_is_not_nagged(self, tool, storage):
        ref = await storage.store("sdf", b"molblock", metadata={})
        result = await tool.execute({"artifact_ref": ref})
        assert "no requirement was checked" not in result.data


class TestSchema:
    def test_no_argument_is_required(self):
        # Either artifact_ref or content works, so neither can be required in
        # the schema; the tool enforces the either-or itself.
        schema = SubmitArtifactTool().get_schema()
        assert schema["function"]["parameters"]["required"] == []

    def test_the_summary_names_the_reference(self):
        tool = SubmitArtifactTool()
        assert "sdf_abc12345" in tool.format_summary({"artifact_ref": "sdf_abc12345"})
