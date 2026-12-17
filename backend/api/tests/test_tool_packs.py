# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Core + Domain Capability Packs, Harbor eval routing, and mid-turn LangGraph unlock."""

from __future__ import annotations

import os
import sys
import tomllib
import types
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool

from api.graph.agent import build_agent_graph
from api.skills.registry import get_skill_registry
from api.skills.session_store import get_skill_session_store
from api.skills.tools import LoadSkillTool
from api.tools.packs import (
    ALL_PACK_COVERED_TOOL_NAMES,
    CAPABILITY_PACKS,
    CORE_TOOL_NAMES,
    GATED_PACK_TOOL_NAMES,
    infer_intent_tools_from_text,
    select_active_tools,
)
from api.tools.registry import ToolRegistry, _register_default_tools

REPO_ROOT = Path(__file__).resolve().parents[3]
EVAL_TASKS_DIR = REPO_ROOT / "evals" / "tasks"


class TestPackCompleteness:
    """Every registered builtin + workflow tool must belong to Core or a CapabilityPack."""

    def test_every_registered_tool_is_assigned_to_core_or_a_pack(self, monkeypatch):
        monkeypatch.setenv("MD_SERVICE_URL", "http://md:8000")
        monkeypatch.setenv("GNINA_SERVICE_URL", "http://gnina:8000")
        monkeypatch.delenv("AEVOM_TOOL_ALLOWLIST", raising=False)
        monkeypatch.delenv("AEVOM_TOOL_DENYLIST", raising=False)

        from api.graph.llm import ChatAevomLLM
        from api.graph.workflows import build_workflow_tools

        reg = ToolRegistry()
        _register_default_tools(reg)
        builtin_names = set(reg._tools.keys()) - {"http_request"}

        llm_stub = ChatAevomLLM(client=object())
        wf_names = {t.name for t in build_workflow_tools(llm_stub, [])}

        full_surface = builtin_names | wf_names
        orphaned = full_surface - ALL_PACK_COVERED_TOOL_NAMES
        unknown = ALL_PACK_COVERED_TOOL_NAMES - full_surface

        assert not orphaned, f"Unassigned builtin/workflow tools: {sorted(orphaned)}"
        assert not unknown, f"Pack references non-existent tools: {sorted(unknown)}"
        assert CORE_TOOL_NAMES & GATED_PACK_TOOL_NAMES == frozenset()
        assert len(CAPABILITY_PACKS) >= 6

    def test_custom_mcp_or_nim_tools_are_never_gated_out(self):
        async def _noop(x: str = "") -> str:
            return x

        mcp_tool = StructuredTool.from_function(
            coroutine=_noop, name="mcp_chembl__search", description="MCP tool"
        )
        gated_md = StructuredTool.from_function(
            coroutine=_noop, name="md_equilibrate", description="MD tool"
        )
        core_dock = StructuredTool.from_function(
            coroutine=_noop, name="vina_dock", description="Core dock"
        )

        active = select_active_tools([mcp_tool, gated_md, core_dock])
        assert [t.name for t in active] == ["mcp_chembl__search", "vina_dock"]

    def test_escape_hatches_bind_all_tools(self, monkeypatch):
        async def _noop(x: str = "") -> str:
            return x

        gated_md = StructuredTool.from_function(
            coroutine=_noop, name="md_equilibrate", description="MD tool"
        )
        core_dock = StructuredTool.from_function(
            coroutine=_noop, name="vina_dock", description="Core dock"
        )

        monkeypatch.setenv("AEVOM_DYNAMIC_TOOL_PACKS", "false")
        assert [t.name for t in select_active_tools([gated_md, core_dock])] == [
            "md_equilibrate",
            "vina_dock",
        ]

        monkeypatch.setenv("AEVOM_DYNAMIC_TOOL_PACKS", "true")
        monkeypatch.setenv("AEVOM_TOOL_ALLOWLIST", "md_equilibrate,vina_dock")
        assert [t.name for t in select_active_tools([gated_md, core_dock])] == [
            "md_equilibrate",
            "vina_dock",
        ]


class TestHarborEvalTaskIntentCoverage:
    """All 7 Harbor eval instructions must expose their required tools on Turn 1."""

    def test_every_eval_task_instruction_activates_its_required_tools(self):
        if not EVAL_TASKS_DIR.is_dir():
            pytest.skip("evals/tasks directory not present")

        task_dirs = sorted(
            p for p in EVAL_TASKS_DIR.iterdir() if (p / "task.toml").is_file()
        )
        assert len(task_dirs) >= 7

        for task_dir in task_dirs:
            cfg = tomllib.loads((task_dir / "task.toml").read_text())
            instruction = (task_dir / "instruction.md").read_text()
            expect = (cfg.get("metadata") or {}).get("expect") or {}
            required = set(expect.get("required_tools") or ()) | set(
                expect.get("required_tool_sequence") or ()
            )
            available_on_turn_1 = CORE_TOOL_NAMES | infer_intent_tools_from_text(
                instruction
            )
            missing = required - available_on_turn_1
            assert not missing, (
                f"Eval task {task_dir.name!r} requires {sorted(required)}, "
                f"but Turn-1 available tools missed {sorted(missing)}"
            )


class TestMidTurnLangGraphUnlockAndSessionIsolation:
    """Calling load_skill on Iteration 1 unlocks its pack on Iteration 2 and stays sticky for that session."""

    @pytest.mark.asyncio
    async def test_load_skill_unlocks_md_tools_on_next_iteration_and_isolates_sessions(
        self, monkeypatch
    ):
        # Stub api.redis so refresh_state_from_backends runs cleanly without a Redis server
        fake_kv: dict[str, str] = {}

        class _StubRedis:
            def __await__(self):
                if False:
                    yield None
                return self

            async def get(self, key: str):
                return fake_kv.get(key)

            async def set(self, key: str, val: str, ex: int | None = None):
                fake_kv[key] = val
                return True

            async def keys(self, pattern: str = "*"):
                return []

        stub_redis = _StubRedis()
        monkeypatch.setitem(
            sys.modules,
            "api.redis",
            types.SimpleNamespace(get_redis=lambda: stub_redis),
        )
        monkeypatch.delenv("AEVOM_DYNAMIC_TOOL_PACKS", raising=False)
        monkeypatch.delenv("AEVOM_TOOL_ALLOWLIST", raising=False)

        get_skill_registry().load_builtin_skills()
        store = get_skill_session_store()
        await store.clear_activated_tools()

        load_skill_instance = LoadSkillTool()

        async def _call_load_skill(skill_id: str) -> str:
            load_skill_instance._session_id = current_session["id"]
            load_skill_instance._storage = None
            res = await load_skill_instance.execute({"skill_id": skill_id})
            return res.to_tool_response()

        async def _call_md_equilibrate(structure_ref: str) -> str:
            return f"Started MDeq job on {structure_ref}"

        async def _call_vina_dock(ligand_sdf_ref: str) -> str:
            return f"Docked {ligand_sdf_ref}"

        lc_tools = [
            StructuredTool.from_function(
                coroutine=_call_load_skill,
                name="load_skill",
                description="Load a skill",
            ),
            StructuredTool.from_function(
                coroutine=_call_md_equilibrate,
                name="md_equilibrate",
                description="Gated MD tool",
            ),
            StructuredTool.from_function(
                coroutine=_call_vina_dock,
                name="vina_dock",
                description="Core docking tool",
            ),
        ]

        seen_toolsets: list[set[str]] = []
        current_session = {"id": "sess_alpha"}

        class _BoundFakeLLM:
            def __init__(self, tool_names: set[str], step_state: dict[str, int]):
                self._tool_names = tool_names
                self._step_state = step_state
                self.kwargs = {
                    "tools": [
                        {"type": "function", "function": {"name": n, "parameters": {}}}
                        for n in sorted(tool_names)
                    ]
                }

            async def ainvoke(self, messages: list[Any]) -> AIMessage:
                seen_toolsets.append(set(self._tool_names))
                idx = self._step_state["calls"]
                self._step_state["calls"] += 1
                if idx == 0:
                    # Iteration 1 of Turn 1: call load_skill("molecular-dynamics")
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "tc_1",
                                "name": "load_skill",
                                "args": {"skill_id": "molecular-dynamics"},
                            }
                        ],
                    )
                if idx == 1:
                    # Iteration 2 of Turn 1: md_equilibrate is now bound -> call it!
                    assert "md_equilibrate" in self._tool_names
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "tc_2",
                                "name": "md_equilibrate",
                                "args": {"structure_ref": "pdb_1ubq0000"},
                            }
                        ],
                    )
                return AIMessage(content="Completed.")

        class _FakeLLM:
            client = None

            def __init__(self):
                self.state = {"calls": 0}

            def bind_tools(self, tools: list[Any]) -> _BoundFakeLLM:
                return _BoundFakeLLM({t.name for t in tools}, self.state)

            async def ainvoke(self, messages: list[Any]) -> AIMessage:
                return AIMessage(content="Fallback")

        fake_llm = _FakeLLM()
        graph = build_agent_graph(
            fake_llm, lc_tools, "BASE PROMPT", include_workflows=False
        )

        def _base_state(session_id: str, prompt: str) -> dict[str, Any]:
            return {
                "messages": [HumanMessage(content=prompt)],
                "viewer_state": {"is_empty": True, "structures": []},
                "storage_state": {"is_empty": True, "artifacts": []},
                "selections": [],
                "findings": [],
                "tool_budgets": [],
                "candidates": [],
                "exclusions": [],
                "nim_notices": [],
                "job_notices": [],
                "compaction": {},
                "request_id": f"req_{session_id}",
                "session_id": session_id,
                "total_episode_input_tokens": 0,
                "total_episode_output_tokens": 0,
                "iteration_count": 0,
            }

        # Turn 1 in sess_alpha (neutral prompt without MD keywords):
        # - Iteration 1 sees ONLY Core tools (load_skill, vina_dock)
        # - Iteration 2 (after load_skill) sees md_equilibrate unlocked!
        await graph.ainvoke(_base_state("sess_alpha", "Inspect ubiquitin 1UBQ."))
        assert seen_toolsets[0] == {"load_skill", "vina_dock"}
        assert seen_toolsets[1] == {"load_skill", "md_equilibrate", "vina_dock"}

        # Turn 2 in sess_alpha (follow-up prompt): md_equilibrate stays sticky!
        seen_toolsets.clear()
        await graph.ainvoke(_base_state("sess_alpha", "What next?"))
        assert seen_toolsets[0] == {"load_skill", "md_equilibrate", "vina_dock"}

        # Turn 1 in sess_beta (isolated session): still sees ONLY Core tools!
        seen_toolsets.clear()
        current_session["id"] = "sess_beta"
        await graph.ainvoke(_base_state("sess_beta", "Hello there."))
        assert seen_toolsets[0] == {"load_skill", "vina_dock"}

        await store.clear_activated_tools()


class TestLibraryDockingAndViewerStateSummaries:
    def test_del_library_and_conserved_waters_prompt_unlocks_both_packs(self):
        prompt = (
            "I've uploaded some structures. First, identify conserved waters in the PGK2 xtal structure. "
            "Try various combinations of the five conserved waters to see if you can reproduce the activity "
            "trend observed in the DEL library. For each combination, dock at least 150 compounds of the "
            "DEL library, and correlate the binding affinity with the IC50s in the CSV file."
        )
        inferred = infer_intent_tools_from_text(prompt)
        assert {
            "crystal_waters",
            "prepare_receptor",
            "dock_library",
            "rank_by_labeled_actives",
        } <= inferred

    def test_single_ligand_docking_does_not_unlock_dock_library(self):
        inferred = infer_intent_tools_from_text("Dock imatinib into ABL1 crystal structure.")
        assert "dock_library" not in inferred

    def test_viewer_state_summarizes_pdb_chains_residues_and_waters(self):
        from api.tools.viewer_state import _summarize_structure_data

        pdb_text = (
            "ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00  0.00           N\n"
            "ATOM      2  CA  ALA A   1      11.639   6.071  -5.147  1.00  0.00           C\n"
            "HETATM    3  C1  LIG A 501      12.000   5.000  -4.000  1.00  0.00           C\n"
            "HETATM    4  O   HOH S  53      13.000   4.000  -3.000  1.00  0.00           O\n"
            "END\n"
        )
        stats = _summarize_structure_data(pdb_text, "pdb")
        assert stats["chain_ids"] == ["A", "S"]
        assert stats["residue_count"] == 3
        assert stats["atom_count"] == 4
        assert stats["has_polymer"] is True
        assert stats["has_ligand"] is True
        assert stats["has_water"] is True
