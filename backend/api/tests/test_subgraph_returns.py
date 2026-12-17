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

"""Tests for how a workflow subgraph's result crosses back to the parent.

The child's trajectory never reaches the parent -- that firewall is why
subgraphs are the best context mechanism in the system. The cost is that
anything the child measured has to cross the boundary deliberately. These
tests hold the numbers and the artifact references to that boundary.
"""

import asyncio
from dataclasses import dataclass

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from api.graph.workflows import (
    _render_subgraph_result,
    build_workflow_assembler,
    cap_workflow_result,
)


class TestTheWorkflowsOwnPrompt:
    """A workflow's history is budgeted like the parent's, not sent whole."""

    @dataclass
    class Config:
        context_window: int = 6_000
        max_tokens: int = 1_000

    class LLM:
        def __init__(self, config):
            self.client = type("Client", (), {"config": config})()

    def _state(self, rounds: int) -> dict:
        messages = [HumanMessage(content="Dock these")]
        for index in range(rounds):
            call_id = f"c{index}"
            messages.append(AIMessage(content="", tool_calls=[{"id": call_id, "name": "vina_dock", "args": {}}]))
            messages.append(ToolMessage(content="y" * 4_000 + f" sdf_{index:08d}", tool_call_id=call_id, name="vina_dock"))
        return {"messages": messages, "storage_state": {}, "viewer_state": {}, "selections": [], "findings": []}

    def test_the_system_prompt_is_static_and_the_envelope_is_last(self):
        assemble = build_workflow_assembler(self.LLM(self.Config()), None, "DOCKING SYSTEM")
        messages = assemble(self._state(1))

        assert isinstance(messages[0], SystemMessage) and messages[0].content == "DOCKING SYSTEM"
        assert messages[-1].content.startswith("[VIEWER STATE")

    def test_a_long_workflow_is_degraded_without_orphaning_a_call(self):
        assemble = build_workflow_assembler(self.LLM(self.Config()), None, "DOCKING SYSTEM")
        messages = assemble(self._state(12))

        assert any("truncated" in str(m.content) or len(str(m.content)) < 300 for m in messages if isinstance(m, ToolMessage))
        announced = {c["id"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls}
        answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
        assert announced == answered


class TestTheWorkflowResultIsCapped:
    def test_an_oversized_result_is_cut_like_any_tool_output(self):
        capped = asyncio.run(cap_workflow_result("run_docking_workflow", "z" * 50_000))
        assert len(capped) < 50_000

    def test_a_normal_result_is_untouched(self):
        assert asyncio.run(cap_workflow_result("run_docking_workflow", "Docked.")) == "Docked."


class TestRendering:
    def test_the_childs_own_answer_leads(self):
        out = _render_subgraph_result({"summary": "Docked and visualised."})
        assert out.startswith("Docked and visualised.")

    def test_artifacts_are_named_so_the_parent_can_use_them(self):
        """The parent never saw the child's tool output, so refs must be listed."""
        out = _render_subgraph_result({
            "summary": "Done.",
            "artifacts_created": ["pdb_c3c3c3c3", "sdf_a1b2c3d4"],
        })
        assert "Artifacts created: pdb_c3c3c3c3, sdf_a1b2c3d4" in out

    def test_measurements_point_at_the_session_log_rather_than_repeat_it(self):
        """The ledger already carries the numbers into the next prompt verbatim."""
        out = _render_subgraph_result({
            "summary": "The ligand binds strongly.",
            "findings": [
                {"summary": "vina_dock(lig=sdf_a1b2c3d4) -> -9.50 kcal/mol", "turn_seq": 3, "iteration": 4},
                {"summary": "openfold3(seq=sequence_11223344) -> pLDDT 87.3", "turn_seq": 3, "iteration": 4},
            ],
        })
        assert "-9.50 kcal/mol" not in out
        assert "2 results" in out
        assert "[SESSION LOG] under T3.4" in out

    def test_an_empty_workflow_still_says_something(self):
        out = _render_subgraph_result({})
        assert "no output" in out

    def test_nothing_measured_adds_no_empty_section(self):
        out = _render_subgraph_result({"summary": "Done.", "findings": []})
        assert out == "Done."

    def test_findings_without_summaries_add_no_empty_section(self):
        out = _render_subgraph_result({"summary": "Done.", "findings": [{}]})
        assert out == "Done."
