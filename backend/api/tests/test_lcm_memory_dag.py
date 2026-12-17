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

"""End-to-end verification of the Lossless Context Management (LCM) Memory Upgrade.

Covers:
1. Append-only LCM Summary DAG (d0 leaf nodes + d1 condensed nodes at fanout >= 4).
2. Truncation-safe summarizer (finish_reason == "length" guard, reasoning leak
   stripping, ModelConfig.get_extra_body thinking guard, 3-level LCM escalation,
   and anti-summary-poisoning).
3. Degenerate whitespace sanitizer, provider usage.prompt_tokens calibration
   anchor, and async between-turn PendingSummaryCoordinator.
4. Slice-ref deduplication, statistical SAR scalar extraction, and stratified
   [SESSION LOG] / [STORAGE STATE] envelopes.
5. 4-store search_session_history, non-re-wrapping expand_id paging, and
   bounded sub-query recall (lcm_expand_query port).
6. 8-turn diverse drug discovery workflow (receptor/water prep, 2 rounds of
   Vina library docking, gate/ADMET filtering, 3 Boltz-2 complex runs, SAR
   correlations, truncation fault injection, and Turn 8 cross-turn recall).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import pytest
import pytest_asyncio
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from api.context.assembler import ContextAssembler
from api.context.compaction import (
    FALLBACK_SUMMARY_MARKER,
    SummarizerCallOutcome,
    is_incomplete_finish_reason,
    maybe_compact,
    strip_reasoning_leak,
)
from api.context.coordinator import (
    await_pending_compaction,
    clear_coordinator_state,
    get_session_usage_anchor,
    record_session_usage_anchor,
    schedule_post_turn_compaction,
)
from api.context.lcm_dag import (
    collapse_slice_refs,
    format_collapsed_refs_with_counts,
    render_active_dag,
    sanitize_degenerate_whitespace,
    select_condensation_group,
)
from api.context.rehydrate import rehydrate_messages
from api.context.responses import degrade_responses_input, sanitize_responses_input
from api.conversations import (
    ConversationStore,
    TurnRecorder,
    extract_finding,
    reset_recorder,
    set_recorder,
)
from api.db.models import Base
from api.llm.config import ModelConfig
from api.state.format import format_session_log, format_storage_state
from api.storage import DataStorageService, InMemoryDataArtifactRepository
from api.tools.base import BaseTool, DataIOCategory, ToolResult, ToolType
from api.tools.registry import ToolRegistry
from api.tools.session_history import SearchSessionHistoryTool

pytest.importorskip("aiosqlite", reason="async SQLite driver for LCM DAG tests")


@compiles(JSONB, "sqlite")
def _jsonb_as_json(element, compiler, **kw):  # pragma: no cover
    return "JSON"


@compiles(UUID, "sqlite")
def _uuid_as_char(element, compiler, **kw):  # pragma: no cover
    return "CHAR(36)"


@pytest_asyncio.fixture
async def db_factory():
    clear_coordinator_state()
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    clear_coordinator_state()
    await engine.dispose()


@dataclass
class _WindowModel:
    context_window: int = 32_000
    max_tokens: int = 2_048
    envelope_role: str = "user"
    retains_reasoning: bool = False
    requires_thought_signatures: bool = False


def _make_storage() -> DataStorageService:
    return DataStorageService(repository=InMemoryDataArtifactRepository())


# ---------------------------------------------------------------------------
# 1. Append-only LCM Summary DAG & Condensation
# ---------------------------------------------------------------------------


class TestLCMSummaryDAGAndCondensation:
    @pytest.mark.asyncio
    async def test_append_only_leaves_and_fanout4_condensation(self, db_factory):
        session_id = "lcm-dag-condense-01"
        async with db_factory() as db:
            store = ConversationStore(db)
            conv = await store.get_or_create_conversation(session_id, "nemotron-test")
            leaves = []
            for idx in range(1, 5):
                node = await store.record_summary_node(
                    conv.id,
                    kind="leaf",
                    depth=0,
                    min_turn_seq=idx,
                    max_turn_seq=idx,
                    content=(
                        f"## Decisions\n- Completed turn {idx} milestone.\n"
                        f"## Key artifacts\n- pdb_0000000{idx}\n" + ("detail " * 500)
                    ),
                    token_count=950,
                    artifact_refs=[f"pdb_0000000{idx}"],
                )
                leaves.append(node)
            await db.commit()

            active_before = await store.get_active_summary_nodes(conv.id)
            assert len(active_before) == 4
            picked = select_condensation_group(active_before)
            assert picked is not None
            depth_level, group = picked
            assert depth_level == 0 and len(group) == 4

            parent = await store.record_summary_node(
                conv.id,
                kind="condensed",
                depth=1,
                min_turn_seq=1,
                max_turn_seq=4,
                content=(
                    "## Decisions\n- Condensed turns T1..T4.\n"
                    "## Key artifacts\n- pdb_00000001, pdb_00000002, pdb_00000003, pdb_00000004"
                ),
                token_count=220,
                artifact_refs=[f"pdb_0000000{i}" for i in range(1, 5)],
                child_ids=[n["id"] for n in group],
                supersede_ids=[n["id"] for n in group],
            )
            await db.commit()

            active_after = await store.get_active_summary_nodes(conv.id)
            assert [n["id"] for n in active_after] == [parent["id"]]
            assert active_after[0]["depth"] == 1

            # Superseded child leaves are NEVER deleted -- they stay inspectable!
            children = await store.get_summary_children(
                session_id, [n["id"] for n in group]
            )
            assert len(children) == 4
            assert all(c["superseded_by_id"] == parent["id"] for c in children)

            rendered = render_active_dag(active_after)
            assert f'id="{parent["id"]}"' in rendered
            assert 'kind="condensed"' in rendered
            assert 'turns="T1..T4"' in rendered


# ---------------------------------------------------------------------------
# 2. Truncation Guards, 3-Level Escalation & Anti-Poisoning
# ---------------------------------------------------------------------------


class TestThreeLevelEscalationAndAntiPoisoning:
    def test_thinking_extra_body_guard_protects_non_thinking_models(self):
        nemotron = ModelConfig(
            id="nemotron-test",
            name="nvidia/nemotron",
            base_url="http://localhost/v1",
            supports_reasoning=True,
            thinking_param="enable_thinking",
        )
        assert nemotron.get_extra_body(enable_thinking=False) == {
            "chat_template_kwargs": {"enable_thinking": False}
        }

        non_thinking = ModelConfig(
            id="muse-glimmer-test",
            name="muse-glimmer",
            base_url="http://localhost/v1",
            supports_reasoning=True,
            thinking_param="",
        )
        # Models with thinking_param="" must NEVER receive chat_template_kwargs
        assert non_thinking.get_extra_body(enable_thinking=False) == {}

    def test_finish_reason_and_reasoning_leak_helpers(self):
        assert is_incomplete_finish_reason("length") is True
        assert is_incomplete_finish_reason("max_tokens") is True
        assert is_incomplete_finish_reason("incomplete") is True
        assert is_incomplete_finish_reason("stop") is False
        assert strip_reasoning_leak(
            "<think>internal CoT</think>\n## Decisions\n- Kept."
        ) == ("## Decisions\n- Kept.", False)
        # Unclosed <think> when reasoning starved output tokens -> ("", True)
        assert strip_reasoning_leak("<think>spent all 8192 tokens thinking...") == (
            "",
            True,
        )

    @pytest.mark.asyncio
    async def test_truncated_summarizer_escalates_without_poisoning_prior_leaf(
        self, db_factory
    ):
        session_id = "lcm-escalation-antipoison"
        # Seed Turns 1..4 with an existing validated leaf covering T1..T2
        for t in range(1, 5):
            rec = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
            await rec.record_user(f"Turn {t}: evaluate compound_{t} on PGK2 (" + ("x" * 2400) + ")")
            await rec.record_assistant(
                f"Turn {t} result: compound_{t} scored {-7.0 - t * 0.4:.2f} kcal/mol [sdf_0000000{t}] "
                + ("detail " * 350)
            )
            if t == 2:
                stored = await rec.record_summary_nodes(
                    [
                        {
                            "kind": "leaf",
                            "depth": 0,
                            "min_turn_seq": 1,
                            "max_turn_seq": 2,
                            "content": (
                                "## User goals and constraints\n- Screen PGK2 series.\n"
                                "## Work done\n- T1..T2 validated baseline (-7.40, -7.80 kcal/mol).\n"
                                "## Key artifacts\n- sdf_00000001, sdf_00000002"
                            ),
                            "token_count": 120,
                            "artifact_refs": ["sdf_00000001", "sdf_00000002"],
                        }
                    ],
                    model_id="nemotron-test",
                )
                original_leaf_id = stored[0]["id"]

        # Open Turn 5 and trigger compaction where BOTH Level 1 & Level 2
        # starve on reasoning tokens (finish_reason="length", mid-word cut!).
        rec5 = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
        await rec5.record_user("Turn 5: synthesize all docking results.")

        async with db_factory() as db:
            compaction, raw_tail = await ConversationStore(db).get_context_transcript(
                session_id
            )
        messages = [*rehydrate_messages(raw_tail), HumanMessage(content="Turn 5 synthesis")]

        calls: list[bool] = []

        async def starving_call_with_meta(
            system: str, user: str, retry_boost: bool = False
        ) -> SummarizerCallOutcome:
            calls.append(retry_boost)
            return SummarizerCallOutcome(
                content="## Work done\n- Docked compounds ranks 751-139",
                finish_reason="length",
                reasoning_chars=16_000,
            )

        async def starving_summarizer(system: str, user: str) -> str:
            return "## Work done\n- Docked compounds ranks 751-139"

        starving_summarizer.call_with_meta = starving_call_with_meta  # type: ignore[attr-defined]

        tight_model = _WindowModel(context_window=6_500, max_tokens=1_024)
        assembler = ContextAssembler(
            "System prompt.",
            config=tight_model,
        )
        state = {
            "messages": messages,
            "compaction": compaction or {},
            "findings": [],
            "viewer_state": {},
            "storage_state": {},
            "selections": [],
        }
        res = await maybe_compact(
            assembler,
            state,
            starving_summarizer,
            recorder=rec5,
            model_id="nemotron-test",
        )
        # Level 1 (retry_boost=False) -> Level 2 (retry_boost=True) -> Level 3 fallback!
        assert calls[:2] == [False, True]
        assert res is not None
        nodes = res.state["nodes"]
        assert len(nodes) >= 2

        # CRITICAL: Turn 1..2's validated leaf was NEVER overwritten or poisoned!
        assert nodes[0]["id"] == original_leaf_id
        assert "sdf_00000001" in nodes[0]["content"]
        # Newly folded leaf node(s) got clean Level 3 deterministic fallback with refs intact
        assert nodes[1]["summary_source"] == "deterministic_fallback"
        assert FALLBACK_SUMMARY_MARKER in nodes[1]["content"]
        assert "sdf_00000003" in nodes[1]["content"]


# ---------------------------------------------------------------------------
# 3. Whitespace Sanitizer, Usage Anchor & Async PendingSummaryCoordinator
# ---------------------------------------------------------------------------


class TestWhitespaceSanitizerUsageAnchorAndCoordinator:
    @pytest.mark.asyncio
    async def test_65k_newline_run_sanitized_in_recorder_and_training_responses(
        self, db_factory
    ):
        degenerate = "Boltz-2 PGK2 complex pLDDT 91.2 [mmcif_b2lead03]" + ("\n" * 65_360)
        cleaned, removed = sanitize_degenerate_whitespace(degenerate)
        assert removed > 65_300
        assert "mmcif_b2lead03" in cleaned
        assert len(cleaned) < 120

        rec = await TurnRecorder.open(db_factory, "ws-sanitize-sess", "nemotron-test")
        await rec.record_user("Run Boltz-2")
        await rec.record_assistant(degenerate)
        msgs = await rec.get_turns_messages(1, 1)
        assistant_msgs = [m for m in msgs if m["role"] == "assistant"]
        assert len(assistant_msgs[0]["content"]) < 120

        # Training parity: Responses API input array sanitizer
        rollout_items = [
            {"role": "user", "content": "Run fold"},
            {"type": "function_call_output", "call_id": "c1", "output": degenerate},
        ]
        assert sanitize_responses_input(rollout_items) > 65_300
        report = degrade_responses_input(rollout_items, available_tokens=8_000)
        assert report.degraded_messages == 0

    def test_provider_usage_anchor_prevents_underestimation_blind_spot(self):
        model = _WindowModel(context_window=100_000, max_tokens=4_000)
        msgs = [
            HumanMessage(content="Screen SMILES", additional_kwargs={"turn_seq": 1}),
            AIMessage(content="C1=CC=CC=C1 " * 800),
            HumanMessage(content="Summarize", additional_kwargs={"turn_seq": 2}),
            AIMessage(content="Done"),
            HumanMessage(content="Next", additional_kwargs={"turn_seq": 3}),
            AIMessage(content="Done"),
            HumanMessage(content="Final", additional_kwargs={"turn_seq": 4}),
        ]
        assembler = ContextAssembler("Base", config=model)
        # Without usage_anchor, ~3k heuristic tokens stays well below 85% of ~94k budget
        plan_unanchored = assembler.plan_compaction(
            {"messages": msgs},
            high_water=0.85,
            low_water=0.55,
            keep_turns=2,
            keep_exchanges=6,
            summary_reserve=2_048,
        )
        assert plan_unanchored is None

        # With usage_anchor reporting 88,000 real provider prompt_tokens, compaction triggers!
        state_anchored = {
            "messages": msgs,
            "usage_anchor": {"prompt_tokens": 88_000, "heuristic_tokens": 3_200},
        }
        plan_anchored = assembler.plan_compaction(
            state_anchored,
            high_water=0.85,
            low_water=0.55,
            keep_turns=2,
            keep_exchanges=6,
            summary_reserve=2_048,
        )
        assert plan_anchored is not None
        assert plan_anchored.estimated_tokens_before > 85_000

        assembler.assemble(state_anchored)
        assert assembler.last_report.anchor_source == "provider_usage"

    @pytest.mark.asyncio
    async def test_async_between_turn_coordinator_precomputes_summary_off_hot_path(
        self, db_factory
    ):
        session_id = "async-coord-session"
        last_rec = None
        for t in range(1, 5):
            rec = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
            await rec.record_user(f"Turn {t} input " + ("ligand_data " * 220))
            await rec.record_assistant(
                f"Turn {t} output [sdf_0000000{t}] " + ("affinity_row " * 220)
            )
            last_rec = rec

        record_session_usage_anchor(
            session_id, prompt_tokens=7_200, heuristic_tokens=5_000
        )
        assert get_session_usage_anchor(session_id) is not None

        fake_client = SimpleNamespace(
            config=SimpleNamespace(
                id="nemotron-test",
                context_window=10_000,
                max_tokens=1_000,
                envelope_role="user",
                retains_reasoning=False,
                requires_thought_signatures=False,
            ),
            complete=lambda messages, **kw: SimpleNamespace(
                content=(
                    "## User goals and constraints\n- Ligand series screen.\n"
                    "## Work done\n- Completed turns.\n"
                    "## Key artifacts\n- sdf_00000001, sdf_00000002"
                ),
                finish_reason="stop",
            ),
        )

        task = schedule_post_turn_compaction(
            session_id=session_id,
            conversation_id=last_rec.conversation_id,
            db_session_factory=db_factory,
            client=fake_client,
            rendered_system_prompt="System prompt",
        )
        assert task is not None
        ok = await await_pending_compaction(session_id, timeout_s=5.0)
        assert ok is True

        async with db_factory() as db:
            compaction, _ = await ConversationStore(db).get_context_transcript(
                session_id
            )
        assert compaction is not None
        assert compaction["nodes"]
        assert compaction["through_turn_seq"] >= 2


# ---------------------------------------------------------------------------
# 4. Slice-Ref Collapse, Statistical Scalars & Stratified Envelopes
# ---------------------------------------------------------------------------


class TestStratifiedEnvelopeAndSliceRefCollapse:
    def test_dock_library_40_slice_refs_collapse_cleanly(self):
        slices = [f"sdf_64014af4:{i}" for i in range(1, 41)] + ["csv_da50a289"]
        assert collapse_slice_refs(slices) == ["sdf_64014af4", "csv_da50a289"]
        assert format_collapsed_refs_with_counts(slices) == [
            "sdf_64014af4 (40 slices)",
            "csv_da50a289",
        ]

        dock_text = "\n".join(
            f"cmpd_{i:<4}  {-9.4 + i * 0.05:>6.2f}  1  sdf_64014af4:{i}"
            for i in range(1, 41)
        ) + "\nEvery score is in csv_99887766."
        result = ToolResult.text(
            dock_text,
            metadata={
                "receptor_ref": "pdb_fe6d67d0",
                "poses_ref": "sdf_64014af4",
                "scores_ref": "csv_99887766",
                "n_compounds": 150,
                "top_affinity_kcal_mol": -9.40,
            },
        )
        finding = extract_finding(
            "dock_library", {"receptor_ref": "pdb_fe6d67d0"}, result
        )
        assert finding["output_refs"] == ["csv_99887766", "sdf_64014af4"]
        assert "[sdf_64014af4, csv_99887766]" in finding["summary"]
        assert "(40 slices)" not in finding["summary"]
        assert "sdf_64014af4:40" not in finding["summary"]
        assert len(finding["summary"]) < 180
        assert finding["scalars"]["n_compounds"] == 150
        assert finding["scalars"]["top_affinity_kcal_mol"] == pytest.approx(-9.40)

    def test_python_execute_statistical_scalars_extracted(self):
        stdout = (
            "PGK2 Holo Vina vs IC50 (n = 150): Pearson r = 0.0404, "
            "Spearman rho = -0.0539, p = 0.1334, RMSE = 1.412"
        )
        finding = extract_finding(
            "python_execute", {"code": "corr()"}, ToolResult.text(stdout)
        )
        assert finding["scalars"]["pearson_r"] == pytest.approx(0.0404)
        assert finding["scalars"]["spearman_rho"] == pytest.approx(-0.0539)
        assert finding["scalars"]["p_value"] == pytest.approx(0.1334)
        assert finding["scalars"]["n_compounds"] == 150.0
        assert "Pearson r=0.0404" in finding["summary"]
        assert "Spearman rho=-0.0539" in finding["summary"]

    def test_stratified_session_log_and_storage_state_preserve_turn1_milestones(self):
        findings = [
            {
                "turn_seq": 1,
                "iteration": 1,
                "tool_name": "prepare_receptor",
                "scalars": {},
                "output_refs": ["pdb_holo0001"],
                "summary": "prepare_receptor(pdb=pdb_fe6d67d0) -> prepared holo [pdb_holo0001]",
                "success": True,
            },
            {
                "turn_seq": 2,
                "iteration": 2,
                "tool_name": "python_execute",
                "scalars": {"pearson_r": 0.0404, "spearman_rho": -0.0539},
                "output_refs": [],
                "summary": "python_execute() -> Pearson r=0.0404, Spearman rho=-0.0539",
                "success": True,
            },
            *[
                {
                    "turn_seq": 6,
                    "iteration": i,
                    "tool_name": "python_execute",
                    "scalars": {},
                    "output_refs": [],
                    "summary": f"python_execute() -> loop probe {i}",
                    "success": True,
                }
                for i in range(1, 48)
            ],
        ]
        rendered_log = format_session_log(findings, max_entries=40)
        assert "earlier turn milestones" in rendered_log
        assert "pdb_holo0001" in rendered_log
        assert "Pearson r=0.0404" in rendered_log

        # Storage state with 60 newest mmcif samples + foundational Turn 1 csv & pdb at the bottom
        artifacts = [
            *[
                {
                    "reference": f"mmcif_{i:08d}",
                    "data_type": "mmcif",
                    "description": f"Boltz-2 sample {i}",
                    "metadata": {},
                }
                for i in range(60)
            ],
            {
                "reference": "pdb_fe6d67d0",
                "data_type": "pdb",
                "description": "Uploaded PGK2 holo receptor",
                "metadata": {"uploaded": True},
            },
            {
                "reference": "csv_da50a289",
                "data_type": "csv",
                "description": "PGK2 774 ligand series with IC50",
                "metadata": {"num_rows": 774},
            },
        ]
        rendered_storage = format_storage_state({"artifacts": artifacts}, max_artifacts=20)
        assert "pdb_fe6d67d0" in rendered_storage
        assert "csv_da50a289" in rendered_storage
        assert "earlier mmcif artifacts" in rendered_storage


# ---------------------------------------------------------------------------
# 5. 4-Store Recall, Paged Expansion & Zero Nested text_* Loops
# ---------------------------------------------------------------------------


class _VerboseHistoryProbeTool(BaseTool):
    @property
    def name(self) -> str:
        return "verbose_probe"

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.TEXT_ONLY

    def get_schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": "verbose_probe", "parameters": {"type": "object", "properties": {}}}}

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        return ToolResult.text("HEADER_LINE\n" + ("row_payload_0123456789\n" * 600))


class TestLosslessRecallAndNoNestedTextLoop:
    @pytest.mark.asyncio
    async def test_registry_never_wraps_search_session_history_into_nested_text_blob(
        self, db_factory
    ):
        storage = _make_storage()
        registry = ToolRegistry()
        search_tool = SearchSessionHistoryTool()
        probe_tool = _VerboseHistoryProbeTool()
        registry.register(search_tool)
        registry.register(probe_tool)

        rec = await TurnRecorder.open(db_factory, "no-nested-text-sess", "nemotron-test")
        token = set_recorder(rec)
        try:
            # 1. Normal verbose tool creates 1 overflow text_* artifact
            probe_res = await registry.execute("verbose_probe", {}, storage=storage)
            artifacts_after_probe = await storage.list_artifacts(limit=50)
            text_refs = [
                a["reference"]
                for a in artifacts_after_probe
                if a["data_type"] == "text"
            ]
            assert len(text_refs) == 1
            overflow_ref = text_refs[0]
            assert overflow_ref in probe_res.to_tool_response()

            # 2. Paging that text_* artifact via search_session_history(expand_id=...)
            # NEVER creates a nested text_* artifact!
            page1 = await registry.execute(
                "search_session_history",
                {"expand_id": overflow_ref, "offset_chars": 0, "max_chars": 3000},
                storage=storage,
            )
            assert "HEADER_LINE" in page1.to_tool_response()
            assert "offset_chars=3000" in page1.to_tool_response()

            artifacts_after_search = await storage.list_artifacts(limit=50)
            assert [
                a["reference"]
                for a in artifacts_after_search
                if a["data_type"] == "text"
            ] == [overflow_ref]
        finally:
            reset_recorder(token)


# ---------------------------------------------------------------------------
# 6. End-to-End 8-Turn Diverse Drug Discovery Campaign (with 3 Boltz-2 Calls)
# ---------------------------------------------------------------------------


class TestMultiTurnDiverseDrugDiscoveryWorkflow:
    @pytest.mark.asyncio
    async def test_eight_turn_pgk2_campaign_retains_lossless_memory(
        self, db_factory, monkeypatch
    ):
        """Simulate an 8-turn PGK2 campaign with diverse chemistry tools + 3 Boltz-2 calls."""
        session_id = "pgk2-diverse-8turn-campaign"
        storage = _make_storage()

        # Foundational Turn 1 uploads
        csv_ligands = await storage.store(
            "csv",
            b"compound_id,smiles,ic50_uM\nPGK2_041,c1ccccc1,0.12\nPGK2_118,c1ccncc1,0.34\nPGK2_209,c1cnccc1,0.08\n",
            metadata={"num_rows": 774},
            description="Uploaded 774 PGK2 ligands with experimental IC50",
        )
        pdb_holo_raw = await storage.store(
            "pdb",
            b"HEADER PGK2 HOLO CRYSTAL STRUCTURE\nEND\n",
            metadata={"uploaded": True},
            description="Uploaded PGK2 holo crystal receptor",
        )

        # --- Turn 1: Receptor & Conserved Water Preparation ---
        t1 = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
        await t1.record_user(
            f"Analyze crystal waters in {pdb_holo_raw} and prepare holo and apo receptors for the {csv_ligands} library."
        )
        pdb_holo_prep = await storage.store(
            "pdb",
            b"REMARK PREPARED HOLO RECEPTOR KEEP HOH201 HOH204 HOH312\nEND\n",
            metadata={"source": "prepare_receptor"},
            description="Prepared PGK2 holo receptor retaining 3 catalytic waters",
        )
        pdb_apo_prep = await storage.store(
            "pdb",
            b"REMARK PREPARED APO RECEPTOR WATERS STRIPPED\nEND\n",
            metadata={"source": "prepare_receptor"},
            description="Prepared PGK2 apo receptor (waters stripped)",
        )
        await t1.record_finding(
            "crystal_waters",
            {"pdb_ref": pdb_holo_raw},
            ToolResult.text(
                f"Identified 3 conserved catalytic waters (HOH201, HOH204, HOH312) bridging ASP258/ARG39.",
                metadata={"conserved_waters": 3},
            ),
        )
        await t1.record_finding(
            "prepare_receptor",
            {"pdb_ref": pdb_holo_raw, "keep_waters": True},
            ToolResult.data_reference(
                pdb_holo_prep,
                data_type="pdb",
                message=f"Prepared holo receptor {pdb_holo_prep} and apo {pdb_apo_prep}.",
                metadata={"outputs": [pdb_apo_prep]},
            ),
        )
        await t1.record_assistant(
            f"Prepared holo receptor {pdb_holo_prep} (keeping HOH201/HOH204/HOH312) and apo receptor {pdb_apo_prep}."
        )

        # --- Turn 2: Vina Docking Round 1 (Holo) + SAR Correlation ---
        t2 = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
        await t2.record_user(f"Dock 150 diverse ligands from {csv_ligands} into holo {pdb_holo_prep} and check IC50 correlation.")
        sdf_vina_r1 = await storage.store(
            "sdf",
            b"$$$$\n",
            metadata={"num_records": 150, "source": "dock_library"},
            description=f"150 compounds docked into holo {pdb_holo_prep}",
        )
        csv_vina_r1 = await storage.store(
            "csv",
            b"compound,affinity_kcal_mol\nPGK2_041,-9.42\n",
            metadata={"num_rows": 150},
            description=f"Holo Vina Round 1 scores for {sdf_vina_r1}",
        )
        r1_lines = "\n".join(f"PGK2_{i:03d}  {-9.42 + i*0.02:.2f}  1  {sdf_vina_r1}:{i}" for i in range(1, 41))
        await t2.record_finding(
            "dock_library",
            {"receptor_ref": pdb_holo_prep, "ligands_ref": csv_ligands},
            ToolResult.text(
                f"{r1_lines}\nScores saved in {csv_vina_r1}.",
                metadata={
                    "poses_ref": sdf_vina_r1,
                    "scores_ref": csv_vina_r1,
                    "n_compounds": 150,
                    "top_affinity_kcal_mol": -9.42,
                },
            ),
        )
        await t2.record_finding(
            "python_execute",
            {"code": "holo_sar()"},
            ToolResult.text(
                "Holo Vina Round 1 vs pIC50 (n = 150): Pearson r = 0.0404, Spearman rho = -0.0539, p = 0.1334"
            ),
        )
        await t2.record_assistant(
            f"Holo Vina Round 1 ({csv_vina_r1}, {sdf_vina_r1}) top hit PGK2_041 scored -9.42 kcal/mol; "
            f"global IC50 correlation is flat (Pearson r = 0.0404, Spearman rho = -0.0539, p = 0.1334)."
        )

        # --- Turn 3: Vina Docking Round 2 (Apo) + Gates/ADMET + Updated SAR ---
        t3 = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
        await t3.record_user(f"Re-dock the 150 ligands into apo {pdb_apo_prep}, run molecule_gates and admet_predict, and recompute SAR.")
        sdf_vina_r2 = await storage.store(
            "sdf",
            b"$$$$\n",
            metadata={"num_records": 150, "source": "dock_library"},
            description=f"150 compounds docked into apo {pdb_apo_prep}",
        )
        csv_vina_r2 = await storage.store(
            "csv",
            b"compound,affinity_kcal_mol\nPGK2_209,-8.85\n",
            metadata={"num_rows": 150},
            description=f"Apo Vina Round 2 scores for {sdf_vina_r2}",
        )
        r2_lines = "\n".join(f"PGK2_{i:03d}  {-8.85 + i*0.02:.2f}  1  {sdf_vina_r2}:{i}" for i in range(1, 41))
        await t3.record_finding(
            "dock_library",
            {"receptor_ref": pdb_apo_prep, "ligands_ref": csv_ligands},
            ToolResult.text(
                f"{r2_lines}\nScores saved in {csv_vina_r2}.",
                metadata={
                    "poses_ref": sdf_vina_r2,
                    "scores_ref": csv_vina_r2,
                    "n_compounds": 150,
                    "top_affinity_kcal_mol": -8.85,
                },
            ),
        )
        await t3.record_finding(
            "molecule_gates",
            {"molecules_ref": csv_ligands},
            ToolResult.text("112 of 150 compounds pass Lipinski/PAINS gates; 38 flagged for high TPSA."),
        )
        await t3.record_finding(
            "admet_predict",
            {"molecules_ref": csv_ligands},
            ToolResult.text("Top clean leads PGK2_041, PGK2_118, PGK2_209 show hERG < 0.15 and high solubility."),
        )
        await t3.record_finding(
            "python_execute",
            {"code": "apo_sar()"},
            ToolResult.text(
                "Apo Vina Round 2 vs pIC50 on clean subset (n = 112): Pearson r = 0.1820, Spearman rho = 0.2145, p = 0.0084"
            ),
        )
        await t3.record_assistant(
            f"Apo Vina Round 2 ({csv_vina_r2}) improved rank correlation to Pearson r = 0.1820, Spearman rho = 0.2145 (p = 0.0084); "
            f"selected clean ADMET leads PGK2_041, PGK2_118, and PGK2_209 for co-folding."
        )

        # --- Turn 4: First 2 Boltz-2 Co-Folding Calls + PLIP Interactions ---
        t4 = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
        await t4.record_user("Run Boltz-2 on PGK2_041 and PGK2_118 and profile binding-pocket interactions.")
        mmcif_b1 = await storage.store(
            "mmcif", b"data_b1\n", description="Boltz-2 complex for PGK2_041"
        )
        mmcif_b2 = await storage.store(
            "mmcif", b"data_b2\n", description="Boltz-2 complex for PGK2_118"
        )
        await t4.record_finding(
            "boltz2",
            {"ligand": "PGK2_041"},
            ToolResult.data_reference(
                mmcif_b1,
                data_type="mmcif",
                message=f"Boltz-2 complex stored as {mmcif_b1}.",
                metadata={"plddt_score": 89.4, "iptm_score": 0.842, "affinity_kcal_mol": -9.75},
            ),
        )
        await t4.record_finding(
            "boltz2",
            {"ligand": "PGK2_118"},
            ToolResult.data_reference(
                mmcif_b2,
                data_type="mmcif",
                message=f"Boltz-2 complex stored as {mmcif_b2}.",
                metadata={"plddt_score": 86.1, "iptm_score": 0.809, "affinity_kcal_mol": -9.10},
            ),
        )
        await t4.record_finding(
            "plip_interactions",
            {"complex_ref": mmcif_b1},
            ToolResult.text("PGK2_041 forms salt bridge with ARG39 and H-bonds to ASP258 & GLY373."),
        )
        await t4.record_assistant(
            f"Boltz-2 complexes {mmcif_b1} (PGK2_041: pLDDT 89.4, ipTM 0.842) and "
            f"{mmcif_b2} (PGK2_118: pLDDT 86.1, ipTM 0.809) confirm ARG39/ASP258 engagement."
        )

        # --- Turn 5: 3rd Boltz-2 Call + Degenerate Newline Glitch + Cross-Method SAR ---
        t5 = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
        await t5.record_user("Run the 3rd Boltz-2 fold on PGK2_209 and compare Vina vs Boltz-2 rankings.")
        mmcif_b3 = await storage.store(
            "mmcif", b"data_b3\n", description="Boltz-2 complex for PGK2_209"
        )
        # Also simulate 15 auxiliary conformer mmcif files so storage > 20 items
        for idx in range(15):
            await storage.store(
                "mmcif", f"sample_{idx}".encode(), description=f"Auxiliary sample {idx}"
            )
        await t5.record_finding(
            "boltz2",
            {"ligand": "PGK2_209"},
            ToolResult.data_reference(
                mmcif_b3,
                data_type="mmcif",
                message=f"Boltz-2 complex stored as {mmcif_b3}.",
                metadata={"plddt_score": 91.2, "iptm_score": 0.876, "affinity_kcal_mol": -10.15},
            ),
        )
        await t5.record_finding(
            "python_execute",
            {"code": "compare_methods()"},
            ToolResult.text(
                "Boltz-2 vs pIC50 across leads (n = 3): Pearson r = 0.9412, Spearman rho = 1.0000, RMSE = 0.410"
            ),
        )
        # Inject the exact 65,360-newline degenerate stream glitch from Turn 5 telemetry!
        await t5.record_assistant(
            f"3rd Boltz-2 complex {mmcif_b3} (PGK2_209) achieved best pLDDT 91.2 and ipTM 0.876 "
            f"(Boltz-2 vs pIC50 Pearson r = 0.9412)." + ("\n" * 65_360)
        )

        # --- Turn 6: Compaction w/ Truncation Fault-Injection + High-Frequency Analog Loop ---
        t6 = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
        await t6.record_user("Enumerate 36 R-group analogs around PGK2_209 in python_execute.")

        summarizer_attempts = 0

        async def realistic_summarizer_with_first_call_truncation(
            system: str, user: str, retry_boost: bool = False
        ) -> SummarizerCallOutcome:
            nonlocal summarizer_attempts
            summarizer_attempts += 1
            if summarizer_attempts == 1 and not retry_boost:
                # Simulate Nemotron spending all 8,192 tokens on reasoning on attempt 1!
                return SummarizerCallOutcome(
                    content="## Work done\n- Docked PGK2 ranks 751-139",
                    finish_reason="length",
                    reasoning_chars=16_000,
                )
            return SummarizerCallOutcome(
                content=(
                    "## User goals and constraints\n"
                    f"- Optimize PGK2 inhibitors from {csv_ligands} and {pdb_holo_raw}.\n"
                    "## Decisions\n"
                    f"- Prepared holo ({pdb_holo_prep}, 3 conserved waters) & apo ({pdb_apo_prep}).\n"
                    "- Selected clean ADMET leads PGK2_041, PGK2_118, PGK2_209.\n"
                    "## Work done\n"
                    f"- Holo Vina R1 ({csv_vina_r1}): best -9.42 kcal/mol, Pearson r=0.0404.\n"
                    f"- Apo Vina R2 ({csv_vina_r2}): best -8.85 kcal/mol, Pearson r=0.1820.\n"
                    f"- 3 Boltz-2 runs: {mmcif_b1}, {mmcif_b2}, {mmcif_b3} (PGK2_209 pLDDT 91.2, ipTM 0.876).\n"
                    "## Key artifacts\n"
                    f"- {csv_ligands}, {pdb_holo_raw}, {pdb_holo_prep}, {pdb_apo_prep}, "
                    f"{csv_vina_r1}, {csv_vina_r2}, {mmcif_b1}, {mmcif_b2}, {mmcif_b3}\n"
                    "## Open threads\n"
                    "- Enumerate R-group analogs around PGK2_209."
                ),
                finish_reason="stop",
                reasoning_chars=0,
            )

        async def summarizer_fn(system: str, user: str) -> str:
            out = await realistic_summarizer_with_first_call_truncation(system, user)
            return out.content

        summarizer_fn.call_with_meta = realistic_summarizer_with_first_call_truncation  # type: ignore[attr-defined]

        # Force compaction at start of Turn 6 using usage_anchor calibration
        model = _WindowModel(context_window=20_000, max_tokens=2_048)
        async with db_factory() as db:
            comp_t6, raw_t6 = await ConversationStore(db).get_context_transcript(session_id)
        findings_t6 = await t6.get_findings()
        asm_t6 = ContextAssembler("You are Aevom.", config=model)
        res_t6 = await maybe_compact(
            asm_t6,
            {
                "messages": rehydrate_messages(raw_t6),
                "compaction": comp_t6 or {},
                "findings": findings_t6,
                "viewer_state": {},
                "storage_state": {},
                "selections": [],
                "usage_anchor": {"prompt_tokens": 16_500, "heuristic_tokens": 500},
            },
            summarizer_fn,
            recorder=t6,
            model_id="nemotron-test",
        )
        assert summarizer_attempts >= 2  # Level 1 truncated -> Level 2 recovered!
        assert res_t6 is not None
        assert res_t6.state.get("nodes")

        # Log 36 python_execute analog probes in Turn 6 (total findings > 45!)
        for i in range(1, 37):
            await t6.record_finding(
                "python_execute",
                {"code": f"score_analog({i})"},
                ToolResult.text(f"Analog_{i:02d} QED = {0.65 + (i % 10) * 0.02:.2f}"),
            )
        await t6.record_assistant("Enumerated 36 R-group analogs; Analog_19 has QED 0.83.")

        # --- Turn 7: Follow-up & Second Incremental Leaf ---
        t7 = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
        await t7.record_user("Filter Analog_19 for synthetic accessibility.")
        await t7.record_assistant("Analog_19 SA score is 2.4 (synthetically tractable).")

        # --- Turn 8: Cross-Turn Recall & Synthesis ---
        t8 = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
        await t8.record_user(
            "Summarize our full PGK2 campaign: both receptors, Holo & Apo Vina SAR correlations, "
            "all 3 Boltz-2 runs, and the top analog."
        )

        async with db_factory() as db:
            comp_t8, raw_t8 = await ConversationStore(db).get_context_transcript(session_id)
        assert comp_t8 is not None and comp_t8["nodes"]
        all_findings = await t8.get_findings()
        all_artifacts = await storage.list_artifacts(limit=250)

        asm_t8 = ContextAssembler("You are Aevom.", config=model)
        assembled = asm_t8.assemble(
            {
                "messages": rehydrate_messages(raw_t8),
                "compaction": comp_t8,
                "viewer_state": {},
                "storage_state": {"is_empty": False, "artifacts": all_artifacts},
                "findings": all_findings,
                "selections": [],
            }
        )
        report = asm_t8.last_report
        assert not report.still_over_budget
        assert report.lcm_active_nodes >= 1

        full_prompt_text = "\n".join(str(m.content) for m in assembled)
        # 1. Active LCM Summary DAG preserves receptors, both Vina rounds, and all 3 Boltz-2 complexes
        assert "<summaries>" in full_prompt_text
        for must_have in (
            csv_ligands,
            pdb_holo_raw,
            pdb_holo_prep,
            pdb_apo_prep,
            csv_vina_r1,
            csv_vina_r2,
            mmcif_b1,
            mmcif_b2,
            mmcif_b3,
        ):
            assert must_have in full_prompt_text

        # 2. Stratified [SESSION LOG] & [STORAGE STATE] preserved Turn 1-5 milestones
        #    despite 36 loop calls in Turn 6 and 18 mmcif files in storage!
        envelope_text = str(assembled[-1].content)
        assert "earlier turn milestones" in envelope_text
        assert "Pearson r=0.0404" in envelope_text
        assert "Pearson r=0.1820" in envelope_text
        assert "pLDDT 91.2" in envelope_text
        assert csv_ligands in envelope_text
        assert pdb_holo_raw in envelope_text

        # 3. 4-store search_session_history + expand_id + bounded sub-query recall
        search_tool = SearchSessionHistoryTool()
        search_tool.set_storage(storage)
        token = set_recorder(t8)
        try:
            # 4-store query finds statistical findings + transcript hits from compacted Turn 2!
            corr_res = await search_tool.execute({"query": "Pearson"})
            assert "0.0404" in corr_res.data
            assert "0.1820" in corr_res.data
            assert "0.9412" in corr_res.data

            # Lossless expansion of compacted Turn 1..3 transcript
            t1_expand = await search_tool.execute({"expand_id": "T1..T2"})
            assert "HOH201" in t1_expand.data
            assert "PGK2_041" in t1_expand.data

            # Lossless expansion of LCM summary node ID + bounded sub-query (lcm_expand_query)
            root_id = comp_t8["nodes"][0]["id"]
            fake_llm = SimpleNamespace(
                complete=lambda messages, **kw: SimpleNamespace(
                    content="Holo Vina R1 Pearson r = 0.0404 (p = 0.1334); Apo R2 Pearson r = 0.1820."
                )
            )
            monkeypatch.setattr("api.llm.get_client", lambda: fake_llm)
            subq = await search_tool.execute(
                {
                    "expand_id": root_id,
                    "question": "What were the exact Holo and Apo Pearson r values?",
                }
            )
            assert subq.metadata.get("subquery") is True
            assert "0.0404" in subq.data
            assert "0.1820" in subq.data
        finally:
            reset_recorder(token)


class TestSection1And2Hardening:
    """Regression coverage for Sections 1 & 2 LCM correctness & behavioral fixes."""

    @pytest.mark.asyncio
    async def test_legacy_compaction_promotion_persists_into_dag(self, db_factory):
        """Item 1: promoting a legacy ConversationCompaction persists T1..T2 into the DAG."""
        session_id = "legacy-promotion-session"
        t1 = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
        await t1.record_user("Prepare receptor pdb_11111111.")
        await t1.record_assistant("Prepared holo receptor pdb_11111111.")
        t2 = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
        await t2.record_user("Dock ligand A into pdb_11111111.")
        await t2.record_assistant("Ligand A scored -9.1 kcal/mol in pdb_11111111.")
        # Legacy single-blob compaction covering T1..T2
        await t2.record_compaction(
            "[CONVERSATION SUMMARY through T2]\n## Work done\n- Prepared pdb_11111111; ligand A = -9.1 kcal/mol.",
            through_turn_seq=2,
            model_id="nemotron-test",
            estimated_tokens=30,
        )

        # Turns 3..5 arrive and cross budget, triggering DAG compaction of T3
        for seq in (3, 4, 5):
            rec = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
            await rec.record_user(f"Turn {seq} request " + ("molecule_analysis " * 120))
            await rec.record_assistant(f"Turn {seq} result sdf_0000000{seq} " + ("metric_row " * 120))

        async with db_factory() as db:
            comp_before, history = await ConversationStore(db).get_context_transcript(session_id)
        assert comp_before is not None
        assert not comp_before.get("nodes")  # Legacy-only before migration

        model = _WindowModel(context_window=6_000, max_tokens=512)
        assembler = ContextAssembler("You are Aevom.", config=model)

        async def _summ(system: str, user: str) -> str:
            return "## Work done\n- Completed Turn 3 ligand screening sdf_00000003."

        res = await maybe_compact(
            assembler,
            {
                "messages": rehydrate_messages(history),
                "compaction": comp_before,
                "findings": [],
                "viewer_state": {},
                "storage_state": {},
                "selections": [],
                "usage_anchor": {"prompt_tokens": 5_000, "heuristic_tokens": 1_500},
            },
            _summ,
            recorder=rec,
            model_id="nemotron-test",
        )
        assert res is not None
        assert any(n.get("summary_source") == "legacy" for n in res.new_nodes)

        # Reload next turn from DB: legacy T1..T2 summary MUST survive in the active DAG!
        async with db_factory() as db:
            comp_after, _ = await ConversationStore(db).get_context_transcript(session_id)
        assert comp_after is not None
        nodes = comp_after.get("nodes") or []
        assert len(nodes) >= 2
        assert nodes[0]["min_turn_seq"] == 1 and nodes[0]["max_turn_seq"] == 2
        assert "pdb_11111111" in comp_after["content"]
        assert "sdf_00000003" in comp_after["content"]

    @pytest.mark.asyncio
    async def test_condensation_level3_fallback_preserves_child_metrics(self, db_factory):
        """Item 2: Level-3 fallback during fanout>=4 condensation preserves leaf facts."""
        session_id = "condense-fallback-session"
        rec = None
        for seq in range(1, 9):
            rec = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
            await rec.record_user(f"Run stage {seq} " + ("screening_data " * 80))
            await rec.record_assistant(f"Stage {seq} output ref sdf_0000000{seq} " + ("row " * 80))

        # Seed 4 existing active leaf nodes (T1..T4) exceeding SUMMARY_CONDENSE_TOKEN_THRESHOLD
        filler = "Detailed SAR observations across receptor conformers. " * 90
        existing_leaves = []
        async with db_factory() as db:
            store = ConversationStore(db)
            for idx, (metric, ref) in enumerate(
                [
                    ("Holo Vina Pearson r=0.1456", "pdb_11111111"),
                    ("Apo Vina Spearman rho=0.2810", "pdb_22222222"),
                    ("Boltz-2 PGK2_209 pLDDT=91.2", "mmcif_33333333"),
                    ("ADMET hERG clean lead PGK2_118", "csv_44444444"),
                ],
                start=1,
            ):
                node = await store.record_summary_node(
                    rec.conversation_id,
                    kind="leaf",
                    depth=0,
                    min_turn_seq=idx,
                    max_turn_seq=idx,
                    content=(
                        f"## Decisions\n- Keep {metric} [{ref}].\n"
                        f"## Work done\n- Stage {idx}: {metric} ({ref}). {filler}"
                    ),
                    token_count=900,
                    artifact_refs=[ref],
                )
                existing_leaves.append(node)
            await db.commit()

        async with db_factory() as db:
            comp, history = await ConversationStore(db).get_context_transcript(session_id)
        assert comp is not None and len(comp["nodes"]) == 4

        # Leaf summary succeeds cleanly, but BOTH condensation LLM attempts truncate!
        from api.context.compaction import SummarizerCallOutcome

        async def _call_with_meta(system: str, user: str, *, retry_boost: bool = False):
            if user.startswith("NODES TO CONDENSE"):
                return SummarizerCallOutcome(
                    content="## Decisions\n- Truncated mid-sentence",
                    finish_reason="length",
                    reasoning_chars=12_000,
                )
            return SummarizerCallOutcome(
                content="## Work done\n- Completed T5..T6 sdf_00000005.",
                finish_reason="stop",
            )

        async def _summ(system: str, user: str) -> str:
            return (await _call_with_meta(system, user)).content

        _summ.call_with_meta = _call_with_meta  # type: ignore[attr-defined]

        model = _WindowModel(context_window=12_000, max_tokens=1_000)
        assembler = ContextAssembler("You are Aevom.", config=model)
        res = await maybe_compact(
            assembler,
            {
                "messages": rehydrate_messages(history),
                "compaction": comp,
                "findings": [],
                "viewer_state": {},
                "storage_state": {},
                "selections": [],
                "usage_anchor": {"prompt_tokens": 10_500, "heuristic_tokens": 4_000},
            },
            _summ,
            recorder=rec,
            model_id="nemotron-test",
        )
        assert res is not None
        condensed_nodes = [n for n in res.new_nodes if n["kind"] == "condensed"]
        assert len(condensed_nodes) == 1
        cnode = condensed_nodes[0]
        assert cnode["summary_source"] == "deterministic_fallback"
        # Must preserve rich facts from child leaves rather than empty boilerplate!
        assert "Pearson r=0.1456" in cnode["content"]
        assert "Spearman rho=0.2810" in cnode["content"]
        assert "pLDDT=91.2" in cnode["content"]
        assert "pdb_11111111" in cnode["content"]
        assert "csv_44444444" in cnode["content"]

        # Verify DB superseded the 4 child leaves under the condensed parent
        async with db_factory() as db:
            comp_after, _ = await ConversationStore(db).get_context_transcript(session_id)
        assert any(n["depth"] >= 1 for n in comp_after["nodes"])

    @pytest.mark.asyncio
    async def test_in_turn_and_multichunk_compaction_use_merge_prompt(self):
        """Item 3: summarize_turn and multi-chunk leaf compaction use _MERGE_SYSTEM_PROMPT."""
        from api.context.compaction import (
            _summarize_chunks,
            build_deterministic_fallback_summary,
            summarize_turn,
        )

        captured_systems: list[str] = []

        async def _spy_summ(system: str, user: str) -> str:
            captured_systems.append(system)
            return "## Work done\n- Merged summary."

        # 1. Multi-chunk leaf: chunk 0 is read-only leaf prompt; chunk 1 is merge prompt!
        await _summarize_chunks(
            _spy_summ,
            previous="Prior node content.",
            chunks=[["T3 USER: first chunk"], ["T4 USER: second chunk"]],
            scope="turns T3..T4",
            sections="Work done",
        )
        assert len(captured_systems) == 2
        assert "read-only context" in captured_systems[0]
        assert "integrates both and replaces the PREVIOUS SUMMARY" in captured_systems[1]

        # 2. In-turn replacement summary must always use merge prompt!
        captured_systems.clear()
        await summarize_turn(
            _spy_summ,
            previous_content="## Work done\n- Earlier in-turn exchange 1.",
            exchanges=[("Calling tool", [("vina_dock", {"ligand": "A"}, "score -8.5")])],
            budget_tokens=4_000,
        )
        assert len(captured_systems) == 1
        assert "integrates both and replaces the PREVIOUS SUMMARY" in captured_systems[0]

        # 3. Deterministic fallback preserves prior_summary bullets when merging
        merged_fb = build_deterministic_fallback_summary(
            "T4 TOOL vina_dock({}) -> -9.2 kcal/mol",
            prior_summary="## Work done\n- Earlier step pdb_deadbeef scored -8.1 kcal/mol.",
        )
        assert "pdb_deadbeef" in merged_fb
        assert "-9.2 kcal/mol" in merged_fb

    @pytest.mark.asyncio
    async def test_dag_idempotency_overlap_guard_and_batch_id_remapping(self, db_factory):
        """Item 5: stale leaves cannot re-insert after condensation; overlaps & remaps handled."""
        session_id = "dag-idempotency-session"
        rec = await TurnRecorder.open(db_factory, session_id, "nemotron-test")

        async with db_factory() as db:
            store = ConversationStore(db)
            l1 = await store.record_summary_node(
                rec.conversation_id,
                kind="leaf",
                depth=0,
                min_turn_seq=1,
                max_turn_seq=2,
                content="Leaf T1..T2",
                token_count=20,
            )
            l2 = await store.record_summary_node(
                rec.conversation_id,
                kind="leaf",
                depth=0,
                min_turn_seq=3,
                max_turn_seq=4,
                content="Leaf T3..T4",
                token_count=20,
            )
            c1 = await store.record_summary_node(
                rec.conversation_id,
                kind="condensed",
                depth=1,
                min_turn_seq=1,
                max_turn_seq=4,
                content="Condensed T1..T4",
                token_count=30,
                child_ids=[l1["id"], l2["id"]],
                supersede_ids=[l1["id"], l2["id"]],
            )
            # 1. Stale concurrent worker tries to re-insert already-superseded T1..T2 leaf
            dup_stale = await store.record_summary_node(
                rec.conversation_id,
                kind="leaf",
                depth=0,
                min_turn_seq=1,
                max_turn_seq=2,
                content="Stale duplicate T1..T2",
                token_count=20,
            )
            assert dup_stale["id"] == l1["id"]

            # 2. Overlapping concurrent worker tries to insert T2..T3 while T1..T4 is active
            overlap = await store.record_summary_node(
                rec.conversation_id,
                kind="leaf",
                depth=0,
                min_turn_seq=2,
                max_turn_seq=3,
                content="Overlapping T2..T3",
                token_count=20,
            )
            assert overlap["id"] == c1["id"]

            active = await store.get_active_summary_nodes(rec.conversation_id)
            assert [n["id"] for n in active] == [c1["id"]]

            # 3. Batch ID remapping: existing leaf T5..T6 matched by span gets remapped
            #    in a subsequent condensed node's child_ids & supersede_ids!
            l3_existing = await store.record_summary_node(
                rec.conversation_id,
                kind="leaf",
                depth=0,
                min_turn_seq=5,
                max_turn_seq=6,
                content="Existing T5..T6",
                token_count=20,
            )
            batch = await store.record_summary_nodes(
                rec.conversation_id,
                [
                    {
                        "id": "sum_localleaf000001",
                        "kind": "leaf",
                        "depth": 0,
                        "min_turn_seq": 5,
                        "max_turn_seq": 6,
                        "content": "Different text same span T5..T6",
                        "token_count": 20,
                    },
                    {
                        "id": "sum_localleaf000002",
                        "kind": "leaf",
                        "depth": 0,
                        "min_turn_seq": 7,
                        "max_turn_seq": 8,
                        "content": "Fresh T7..T8",
                        "token_count": 20,
                    },
                    {
                        "id": "sum_localcond000001",
                        "kind": "condensed",
                        "depth": 1,
                        "min_turn_seq": 5,
                        "max_turn_seq": 8,
                        "content": "Condensed T5..T8",
                        "token_count": 30,
                        "child_ids": ["sum_localleaf000001", "sum_localleaf000002"],
                        "supersede_ids": ["sum_localleaf000001", "sum_localleaf000002"],
                    },
                ],
            )
            assert batch[0]["id"] == l3_existing["id"]
            assert l3_existing["id"] in batch[2]["child_ids"]
            active_after = await store.get_active_summary_nodes(rec.conversation_id)
            assert {n["id"] for n in active_after} == {c1["id"], "sum_localcond000001"}
            await db.commit()

    @pytest.mark.asyncio
    async def test_lossless_recall_subquery_hardening_and_condensed_expansion(
        self, db_factory, monkeypatch
    ):
        """Items 6 & 7: lossless >2400-char paging, condensed+query sub-queries, retry & timeout."""
        from api.tools.session_history import SearchSessionHistoryTool, _subquery_token_budget

        session_id = "lossless-recall-hardening"
        rec = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
        await rec.record_user("Compute full correlation table.")
        long_output = ("A" * 3_100) + " EXACT_TAIL_MARKER_0.9876 " + ("B" * 500)
        await rec.record_tool(long_output, tool_call_id="tc_1", name="python_execute")
        await rec.record_assistant("Computed table; see raw output.")
        await rec.record_finding(
            "python_execute",
            {"code": "pearsonr(x, y)"},
            ToolResult.text("Pearson r = 0.9876, p = 1.2e-6"),
        )

        # Create a depth-1 condensed node whose summary omits EXACT_TAIL_MARKER_0.9876
        async with db_factory() as db:
            store = ConversationStore(db)
            leaf = await store.record_summary_node(
                rec.conversation_id,
                kind="leaf",
                depth=0,
                min_turn_seq=1,
                max_turn_seq=1,
                content="High-level summary of Turn 1.",
                token_count=10,
            )
            condensed = await store.record_summary_node(
                rec.conversation_id,
                kind="condensed",
                depth=1,
                min_turn_seq=1,
                max_turn_seq=1,
                content="Condensed overview of Turn 1.",
                token_count=10,
                child_ids=[leaf["id"]],
                supersede_ids=[leaf["id"]],
            )
            await db.commit()

        token = set_recorder(rec)
        try:
            tool = SearchSessionHistoryTool()

            # 1. Lossless paging recovers characters past the old 2,400-char truncation cap!
            page1 = await tool.execute(
                {"expand_id": "T1", "offset_chars": 0, "max_chars": 2_200}
            )
            assert page1.metadata["has_more"] is True
            page2 = await tool.execute(
                {
                    "expand_id": "T1",
                    "offset_chars": page1.metadata["end_chars"],
                    "max_chars": 2_200,
                }
            )
            combined = page1.data + page2.data
            assert "EXACT_TAIL_MARKER_0.9876" in combined
            assert "chars omitted in turn msg" not in combined

            # 2. Sub-query over a depth-1 condensed node inspects underlying raw messages + findings!
            seen_prompts: list[str] = []
            seen_max_tokens: list[int] = []
            calls = 0

            def _retrying_complete(messages, **kw):
                nonlocal calls
                calls += 1
                seen_prompts.append(messages[-1]["content"])
                seen_max_tokens.append(kw.get("max_tokens", 0))
                if calls == 1:
                    # Attempt 1 truncates inside reasoning -> must NOT be returned!
                    return SimpleNamespace(
                        content="<think>Let me check...",
                        finish_reason="length",
                    )
                return SimpleNamespace(
                    content="Exact tail marker is EXACT_TAIL_MARKER_0.9876 (p = 1.2e-6).",
                    finish_reason="stop",
                )

            reasoning_client = SimpleNamespace(
                config=SimpleNamespace(
                    id="nemotron-test",
                    supports_reasoning=True,
                    thinking_param="",
                    provider="openai_compat",
                    max_tokens=16_384,
                ),
                complete=_retrying_complete,
            )
            monkeypatch.setattr("api.llm.get_client", lambda: reasoning_client)
            assert _subquery_token_budget(reasoning_client, 0) == 4_096
            assert _subquery_token_budget(reasoning_client, 1) == 8_192

            res_cond = await tool.execute(
                {
                    "expand_id": condensed["id"],
                    "question": "What is the exact tail marker and p-value?",
                }
            )
            assert res_cond.metadata.get("subquery") is True
            assert calls == 2
            assert seen_max_tokens == [4_096, 8_192]
            assert "EXACT_TAIL_MARKER_0.9876" in seen_prompts[0]
            assert "p=1.2e-06" in seen_prompts[0]
            assert "EXACT_TAIL_MARKER_0.9876" in res_cond.data

            # 3. Always-truncated sub-query falls back to lossless paged text (never truncated answer)
            always_truncated = SimpleNamespace(
                complete=lambda messages, **kw: SimpleNamespace(
                    content="Partial answer cut off", finish_reason="length"
                )
            )
            monkeypatch.setattr("api.llm.get_client", lambda: always_truncated)
            res_fb = await tool.execute(
                {"expand_id": condensed["id"], "question": "Give exact value?"}
            )
            assert res_fb.metadata.get("subquery") is not True
            assert "Partial answer cut off" not in res_fb.data
            assert "Expanded LCM summary" in res_fb.data

            # 4. query + question (without expand_id/turn_seq) runs sub-query instead of ignoring question!
            good_llm = SimpleNamespace(
                complete=lambda messages, **kw: SimpleNamespace(
                    content="Pearson r = 0.9876 (p = 1.2e-6).", finish_reason="stop"
                )
            )
            monkeypatch.setattr("api.llm.get_client", lambda: good_llm)
            res_search_q = await tool.execute(
                {"query": "Pearson", "question": "What is the exact p-value?"}
            )
            assert res_search_q.metadata.get("subquery") is True
            assert "1.2e-6" in res_search_q.data
        finally:
            reset_recorder(token)

    @pytest.mark.asyncio
    async def test_usage_anchor_calibration_isolation_and_coordinator_parity(self, db_factory):
        """Item 8: tool_tokens tracking, proportional shrink, model isolation, anchor clearing."""
        from api.context.coordinator import (
            _filter_active_tool_schemas,
            clear_session_usage_anchor,
            run_post_turn_compaction,
        )

        # 1. Model-scoped anchor isolation
        clear_coordinator_state()
        record_session_usage_anchor(
            "sess-iso", prompt_tokens=50_000, heuristic_tokens=30_000, tool_tokens=15_000, model_id="model-a"
        )
        assert get_session_usage_anchor("sess-iso", model_id="model-a")["tool_tokens"] == 15_000
        assert get_session_usage_anchor("sess-iso", model_id="model-b") is None
        clear_session_usage_anchor("sess-iso", model_id="model-a")
        assert get_session_usage_anchor("sess-iso", model_id="model-a") is None

        # 2. Tool-token stability & proportional scaling on substantial shrink
        model = _WindowModel(context_window=100_000, max_tokens=4_000)
        msgs = [
            HumanMessage(content="Screen SMILES", additional_kwargs={"turn_seq": 1}),
            AIMessage(content="C1=CC=CC=C1 " * 800),
            HumanMessage(content="Next", additional_kwargs={"turn_seq": 2}),
            AIMessage(content="Done"),
            HumanMessage(content="Final", additional_kwargs={"turn_seq": 3}),
        ]
        # Give assembler a large tool schema (~20k tokens) while anchor recorded tool_tokens=1_000
        big_schemas = [
            {"type": "function", "function": {"name": f"t_{i}", "description": "x" * 7_000}}
            for i in range(10)
        ]
        asm = ContextAssembler("Base", config=model, tool_schemas=big_schemas)
        # Substantial shrink: anchor had 60k heuristic -> 90k real (1.5x density), now ~3k heuristic!
        # Proportional scaling gives ~4.5k (well below 85% of ~76k), NOT 90k - 57k = 33k.
        plan_shrunk = asm.plan_compaction(
            {
                "messages": msgs,
                "usage_anchor": {
                    "prompt_tokens": 91_000,
                    "heuristic_tokens": 60_000,
                    "tool_tokens": 1_000,
                },
            },
            high_water=0.10,
            low_water=0.05,
            keep_turns=1,
            keep_exchanges=6,
            summary_reserve=1_000,
        )
        assert plan_shrunk is None  # ~4.5k < 0.10 * ~76k (7.6k); additive bug would have been ~33k!

        # 3. Coordinator filters gated tool schemas to match active packs
        mixed_schemas = [
            {"type": "function", "function": {"name": "search_session_history", "description": "core"}},
            {"type": "function", "function": {"name": "md_equilibrate", "description": "gated md"}},
        ]
        filtered = await _filter_active_tool_schemas(
            mixed_schemas, {"messages": [HumanMessage(content="Hello")]}, "sess-pack-filter"
        )
        filtered_names = [s["function"]["name"] for s in filtered]
        assert "search_session_history" in filtered_names
        assert "md_equilibrate" not in filtered_names

        # 4. Post-turn compaction clears stale usage_anchor for that (session, model)
        session_id = "coord-clear-anchor"
        last_rec = None
        for t in range(1, 5):
            rec = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
            await rec.record_user(f"Turn {t} " + ("ligand " * 250))
            await rec.record_assistant(f"Result {t} " + ("affinity " * 250))
            last_rec = rec
        record_session_usage_anchor(
            session_id, prompt_tokens=7_500, heuristic_tokens=5_000, tool_tokens=0, model_id="nemotron-test"
        )
        fake_client = SimpleNamespace(
            config=SimpleNamespace(
                id="nemotron-test",
                context_window=10_000,
                max_tokens=1_000,
                envelope_role="user",
                retains_reasoning=False,
                requires_thought_signatures=False,
            ),
            complete=lambda messages, **kw: SimpleNamespace(
                content="## Work done\n- Pre-compacted leaf.", finish_reason="stop"
            ),
        )
        out = await run_post_turn_compaction(
            session_id=session_id,
            conversation_id=last_rec.conversation_id,
            db_session_factory=db_factory,
            client=fake_client,
            rendered_system_prompt="You are Aevom.",
        )
        assert out is not None
        assert get_session_usage_anchor(session_id, model_id="nemotron-test") is None

    def test_stratified_session_log_emits_zero_duplicate_lines(self):
        """Item 9: _select_stratified_findings guarantees pinned & recent are strictly disjoint."""
        findings = []
        for i in range(5):
            findings.append(
                {
                    "turn_seq": 1,
                    "iteration": i,
                    "tool_name": "boltz2",
                    "summary": f"t1_milestone_{i} [mmcif_0000000{i}]",
                    "success": True,
                }
            )
        for i in range(10):
            findings.append(
                {
                    "turn_seq": 2,
                    "iteration": i,
                    "tool_name": "dock_library",
                    "summary": f"t2_milestone_{i} [csv_000000{i:02d}]",
                    "success": True,
                }
            )
        for i in range(30):
            findings.append(
                {
                    "turn_seq": 3,
                    "iteration": i,
                    "tool_name": "python_execute",
                    "summary": f"t3_probe_{i}",
                    "success": True,
                }
            )

        log_text = format_session_log(findings, max_entries=40)
        entry_lines = [line for line in log_text.splitlines() if line.startswith("T")]
        assert len(entry_lines) == len(set(entry_lines)), f"Duplicate lines found: {entry_lines}"
        assert len(entry_lines) == 40
        assert any("t1_milestone_" in line for line in entry_lines)


class TestSection3PolishAndParity:
    """Regression tests for Section 3 plan wiring, scalar bounds, storage formatting, and DAG fanout."""

    def test_chemistry_aware_token_estimation_wired_across_budget_assembler_and_responses(self):
        """Item 10a: SMILES-dense messages charge tighter chars/token than English prose."""
        from api.context.assembler import _message_tokens
        from api.context.budget import estimate_messages_tokens
        from api.context.responses import _item_tokens

        smiles_payload = "CC(C)Cc1ccc(C(C)C(=O)O)cc1 " * 40
        prose_payload = ("the docking run finished cleanly " * 40)[: len(smiles_payload)]
        assert len(smiles_payload) == len(prose_payload)

        assert estimate_messages_tokens([{"role": "user", "content": smiles_payload}]) > (
            estimate_messages_tokens([{"role": "user", "content": prose_payload}])
        )
        assert _message_tokens(HumanMessage(content=smiles_payload)) > (
            _message_tokens(HumanMessage(content=prose_payload))
        )
        assert _item_tokens({"type": "function_call_output", "output": smiles_payload}) > (
            _item_tokens({"type": "function_call_output", "output": prose_payload})
        )

    @pytest.mark.asyncio
    async def test_closing_footer_validation_abrupt_truncation_and_leaf_target_tokens(self):
        """Item 10c: missing footer/abrupt cutoff escalates; LEAF_TARGET_TOKENS governs leaves."""
        from api.context.compaction import (
            LEAF_TARGET_TOKENS,
            SummarizerCallOutcome,
            _summarize_chunks,
            has_expansion_footer,
            looks_abruptly_truncated,
        )

        assert has_expansion_footer("## Work done\n- Done.\nExpand for details about: docking poses")
        assert not has_expansion_footer("## Work done\n- Done.")
        assert looks_abruptly_truncated("## Work done\n- Docked compounds (ranks 751-")
        assert looks_abruptly_truncated("## Work done\n```python\nx = 1")
        assert not looks_abruptly_truncated(
            "## Work done\n- Docked compounds.\nExpand for details about: raw poses"
        )

        seen_systems: list[str] = []
        attempts = 0

        async def _call_with_meta(system: str, user: str, *, retry_boost: bool = False):
            nonlocal attempts
            attempts += 1
            seen_systems.append(system)
            if attempts == 1:
                # Proxy falsely reports stop even though closing footer is missing!
                return SummarizerCallOutcome(
                    content="## Work done\n- Docked 150 ligands ranks 1-",
                    finish_reason="stop",
                )
            return SummarizerCallOutcome(
                content=(
                    "## Work done\n- Docked 150 ligands into pdb_11111111.\n"
                    "Expand for details about: per-ligand Vina scores"
                ),
                finish_reason="stop",
            )

        async def _summ(system: str, user: str) -> str:
            return (await _call_with_meta(system, user)).content

        _summ.call_with_meta = _call_with_meta  # type: ignore[attr-defined]

        body, source, _ = await _summarize_chunks(
            _summ,
            previous="",
            chunks=[["T1 USER: Dock 150 ligands."]],
            scope="turns T1..T1",
            sections="Work done",
        )
        assert attempts == 2
        assert source == "retry"
        assert "Expand for details about:" in body
        # Prompt word budget reflects LEAF_TARGET_TOKENS (~540 words), not SUMMARY_MAX_TOKENS (1228)
        assert f"at most {int(LEAF_TARGET_TOKENS * 0.6)} words" in seen_systems[0]

    def test_findings_p_value_bounds_conserved_waters_and_collapsed_more_count(self):
        """Items 10d & 11a: reject invalid stats like p=42; count collapsed refs; render waters."""
        from api.conversations.findings import build_summary, extract_finding

        # Invalid p=42 must be ignored while valid p=0.012 is captured; Pearson r=5.2 ignored
        res_bad_p = ToolResult.text("Pearson r = 0.42, p = 42, iterations = 10")
        finding_bad_p = extract_finding("python_execute", {"code": "corr()"}, res_bad_p)
        assert finding_bad_p["scalars"]["pearson_r"] == pytest.approx(0.42)
        assert "p_value" not in finding_bad_p["scalars"]

        res_mixed_p = ToolResult.text("Pearson r = 0.42, p = 42; calibrated p-value = 0.012")
        finding_mixed_p = extract_finding("python_execute", {"code": "corr()"}, res_mixed_p)
        assert finding_mixed_p["scalars"]["p_value"] == pytest.approx(0.012)

        res_bad_r = ToolResult.text("Pearson r = 5.2, Spearman rho = -1.7")
        finding_bad_r = extract_finding("python_execute", {"code": "corr()"}, res_bad_r)
        assert "pearson_r" not in finding_bad_r["scalars"]
        assert "spearman_rho" not in finding_bad_r["scalars"]

        # conserved_waters metadata from crystal_waters / prepare_receptor flows into findings
        res_waters = ToolResult.text(
            "Receptor pdb_aabbccdd prepared.",
            metadata={"receptor_ref": "pdb_aabbccdd", "conserved_waters": 3},
        )
        finding_w = extract_finding("prepare_receptor", {"structure_ref": "pdb_00001111"}, res_waters)
        assert finding_w["scalars"]["conserved_waters"] == 3.0
        assert "3 conserved waters" in finding_w["summary"]

        # build_summary counts "+N more" from collapsed ref count, not uncollapsed slice count
        slice_refs = [f"sdf_64014af4:{i}" for i in range(1, 41)]
        other_refs = [f"pdb_{i:08x}" for i in range(11)]
        summary_line = build_summary("dock_library", {}, {}, [*other_refs, *slice_refs], True)
        assert "+2 more" in summary_line
        assert "+41 more" not in summary_line

    def test_format_storage_state_oldest_first_pinning_and_no_burst_double_counting(self):
        """Item 11b: Turn-1 foundational artifacts survive >10 newer CSVs; no burst double-count."""
        # Artifacts arrive newest-first: 30 mmcif burst + 12 newer intermediate csvs + 2 Turn-1 files
        artifacts = [
            {"reference": f"mmcif_{i:08x}", "data_type": "mmcif", "description": f"Boltz pose {i}"}
            for i in range(30)
        ]
        artifacts.extend(
            {
                "reference": f"csv_mid{i:05x}",
                "data_type": "csv",
                "description": f"Intermediate table {i}",
            }
            for i in range(12)
        )
        artifacts.extend(
            [
                {
                    "reference": "csv_turn1data",
                    "data_type": "csv",
                    "description": "Uploaded 1380 DEL compounds IC50 table",
                },
                {
                    "reference": "pdb_turn1rec",
                    "data_type": "pdb",
                    "description": "Uploaded PGK2 receptor crystal structure",
                },
            ]
        )

        rendered = format_storage_state({"artifacts": artifacts}, max_artifacts=12)
        # Turn-1 oldest foundational artifacts MUST be pinned ahead of newer intermediate CSVs!
        assert "pdb_turn1rec" in rendered
        assert "csv_turn1data" in rendered
        # 28 collapsed mmcif items are reported in burst note; remaining candidates = 2 + 12 + 2 = 16,
        # slot_budget = 12 - 1 = 11 -> hidden non-burst items = 16 - 11 = 5 (NOT 5 + 28 = 33!).
        assert "+28 earlier mmcif artifacts" in rendered
        assert "and 5 more not shown" in rendered
        assert "and 33 more not shown" not in rendered

    @pytest.mark.asyncio
    async def test_maybe_compact_end_to_end_fanout4_llm_condensation(self, db_factory):
        """Item 11e: maybe_compact drives automatic fanout>=4 normal LLM condensation end-to-end."""
        from api.context.compaction import SummarizerCallOutcome

        session_id = "e2e-fanout4-llm-condensation"
        rec = None
        for seq in range(1, 9):
            rec = await TurnRecorder.open(db_factory, session_id, "nemotron-test")
            await rec.record_user(f"Phase {seq} docking & SAR " + ("ligand_row " * 90))
            await rec.record_assistant(f"Phase {seq} output csv_0000000{seq} " + ("score " * 90))

        # Seed 3 large existing leaves so folding T4..T6 adds leaf #4 and crosses
        # CONDENSED_MIN_FANOUT=4 and SUMMARY_CONDENSE_TOKEN_THRESHOLD=3200!
        pad = "Conserved binding pocket interaction analysis across ligand analogs. " * 140
        async with db_factory() as db:
            store = ConversationStore(db)
            for idx in (1, 2, 3):
                await store.record_summary_node(
                    rec.conversation_id,
                    kind="leaf",
                    depth=0,
                    min_turn_seq=idx,
                    max_turn_seq=idx,
                    content=f"## Work done\n- Turn {idx} ref pdb_0000000{idx}. {pad}",
                    token_count=1_200,
                    artifact_refs=[f"pdb_0000000{idx}"],
                )
            await db.commit()

        async with db_factory() as db:
            comp_before, history = await ConversationStore(db).get_context_transcript(session_id)
        assert len(comp_before["nodes"]) == 3

        condense_calls = 0

        async def _call_with_meta(system: str, user: str, *, retry_boost: bool = False):
            nonlocal condense_calls
            if user.startswith("NODES TO CONDENSE"):
                condense_calls += 1
                return SummarizerCallOutcome(
                    content=(
                        "## Decisions\n- Synthesized Turns 1..6 across pdb_00000001..pdb_00000003 and csv_00000004.\n"
                        "Expand for details about: per-turn docking tables"
                    ),
                    finish_reason="stop",
                )
            return SummarizerCallOutcome(
                content=(
                    "## Work done\n- Folded T4..T6 with csv_00000004.\n"
                    "Expand for details about: analog scores"
                ),
                finish_reason="stop",
            )

        async def _summ(system: str, user: str) -> str:
            return (await _call_with_meta(system, user)).content

        _summ.call_with_meta = _call_with_meta  # type: ignore[attr-defined]

        model = _WindowModel(context_window=12_000, max_tokens=1_000)
        assembler = ContextAssembler("You are Aevom.", config=model)
        res = await maybe_compact(
            assembler,
            {
                "messages": rehydrate_messages(history),
                "compaction": comp_before,
                "findings": [],
                "viewer_state": {},
                "storage_state": {},
                "selections": [],
                "usage_anchor": {"prompt_tokens": 10_500, "heuristic_tokens": 5_000},
            },
            _summ,
            recorder=rec,
            model_id="nemotron-test",
        )
        assert res is not None
        assert condense_calls == 1
        assert res.max_depth == 1
        assert res.summary_source == "llm"

        async with db_factory() as db:
            comp_after, _ = await ConversationStore(db).get_context_transcript(session_id)
        assert comp_after is not None
        assert len(comp_after["nodes"]) == 1
        root = comp_after["nodes"][0]
        assert root["kind"] == "condensed" and root["depth"] == 1
        assert len(root["child_ids"]) == 4
        assert root["min_turn_seq"] == 1 and root["max_turn_seq"] >= 4
        assert "pdb_00000001" in root["content"] and "csv_00000004" in root["content"]


class TestPreCommitHardeningPass:
    """Regression coverage for the pre-commit re-review fixes (Sections 1 & 2)."""

    @pytest.mark.asyncio
    async def test_pg_trgm_queries_include_multitoken_and_ilike_predicates(
        self, db_factory, monkeypatch
    ):
        """Item 1.1: PostgreSQL pg_trgm search ORs multi-token AND(ILIKE) for non-contiguous words."""
        from sqlalchemy.dialects import postgresql

        captured: list[tuple[str, set[Any]]] = []

        class _FakeResult:
            def scalars(self):
                return self

            def all(self):
                return []

        class _CapturingSession:
            async def execute(self, stmt, *args, **kwargs):
                compiled = stmt.compile(dialect=postgresql.dialect())
                captured.append((str(compiled), set(compiled.params.values())))
                return _FakeResult()

        store = ConversationStore(_CapturingSession())  # type: ignore[arg-type]

        async def _always_trgm() -> bool:
            return True

        monkeypatch.setattr(store, "_trigram_available", _always_trgm)

        await store.search_findings("sess-pg", query="PGK2 conserved waters")
        await store.search_summaries("sess-pg", query="PGK2 conserved waters")
        await store.search_transcript_messages("sess-pg", query="PGK2 conserved waters")

        assert len(captured) == 3
        for sql, params in captured:
            assert "word_similarity(" in sql
            assert "ILIKE" in sql
            assert "%PGK2%" in params
            assert "%conserved%" in params
            assert "%waters%" in params

    @pytest.mark.asyncio
    async def test_open_turn_awaits_coordinator_before_open_and_coordinator_pins_conv_id(
        self, db_factory, monkeypatch
    ):
        """Item 1.2: _open_turn awaits pending compaction first, and coordinator pins conversation_id."""
        import ast
        import pathlib

        from api.context.coordinator import run_post_turn_compaction

        # api.main cannot be imported directly under pytest (api/redis.py shadows
        # redis); compile _open_turn directly from main.py's AST and execute it.
        main_src = (pathlib.Path(__file__).resolve().parents[1] / "main.py").read_text()
        main_ast = ast.parse(main_src)
        open_turn_node = next(
            n
            for n in main_ast.body
            if isinstance(n, ast.AsyncFunctionDef) and n.name == "_open_turn"
        )
        ns: dict[str, Any] = {
            "Any": Any,
            "Optional": Optional,
            "ChatRequest": Any,
            "logger": SimpleNamespace(warning=lambda *a, **kw: None),
        }
        exec(compile(ast.Module(body=[open_turn_node], type_ignores=[]), "<main.py>", "exec"), ns)
        _open_turn = ns["_open_turn"]

        events: list[str] = []

        async def _fake_await(session_id: str, timeout_s: float = 8.0) -> bool:
            events.append("await_pending_compaction")
            return True

        orig_open = TurnRecorder.open

        async def _tracked_open(cls, factory, session_id, model_id=None):
            events.append("TurnRecorder.open")
            return await orig_open(factory, session_id, model_id)

        monkeypatch.setattr("api.context.coordinator.await_pending_compaction", _fake_await)
        monkeypatch.setattr(TurnRecorder, "open", classmethod(_tracked_open))

        req = SimpleNamespace(session_id="open-turn-order", message="hello", messages=[])
        await _open_turn(req, "open-turn-order", db_factory, "model-a")
        assert events[:2] == ["await_pending_compaction", "TurnRecorder.open"]

        # Verify conversation_id isolation across a model switch
        sid = "model-switch-isolation"
        conv_a_rec = None
        for seq in range(1, 5):
            conv_a_rec = await orig_open(db_factory, sid, "model-a")
            await conv_a_rec.record_user(f"Model-A turn {seq} " + ("alpha " * 140))
            await conv_a_rec.record_assistant(f"Model-A reply {seq} pdb_0000000{seq} " + ("beta " * 140))
        conv_a_id = conv_a_rec.conversation_id

        # Switch to model-b (creates a newer active conversation on same session)
        conv_b_rec = await orig_open(db_factory, sid, "model-b")
        # SQLite CURRENT_TIMESTAMP has 1-second resolution; advance conv_b.created_at
        # so ORDER BY created_at DESC deterministically selects conv_b as active.
        from datetime import datetime, timedelta, timezone
        from sqlalchemy import update
        from api.db.models import Conversation

        async with db_factory() as db:
            await db.execute(
                update(Conversation)
                .where(Conversation.id == conv_b_rec.conversation_id)
                .values(created_at=datetime.now(timezone.utc) + timedelta(seconds=5))
            )
            await db.commit()
        await conv_b_rec.record_user("Model-B brand new turn")
        await conv_b_rec.record_assistant("Model-B brand new reply")
        assert conv_b_rec.conversation_id != conv_a_id

        async with db_factory() as db:
            store = ConversationStore(db)
            _, hist_a = await store.get_context_transcript(sid, conversation_id=conv_a_id)
            _, hist_b = await store.get_context_transcript(sid)
        assert all("Model-A" in m["content"] for m in hist_a)
        assert all("Model-B" in m["content"] for m in hist_b)

        # Coordinator running for conv_a must summarize conv_a (not conv_b)
        class _MiniClient:
            config = _WindowModel(context_window=6_000, max_tokens=500)

            def complete(self, messages, tools=None, max_tokens=None, disable_thinking=False):
                return SimpleNamespace(
                    content=(
                        "## Work done\n- Summarized Model-A turns with pdb_00000001.\n"
                        "Expand for details about: Model-A details"
                    ),
                    finish_reason="stop",
                    reasoning="",
                )

        res_state = await run_post_turn_compaction(
            session_id=sid,
            conversation_id=conv_a_id,
            db_session_factory=db_factory,
            client=_MiniClient(),
            rendered_system_prompt="You are Aevom.",
            high_water=0.10,
            low_water=0.05,
        )
        assert res_state is not None and res_state.get("nodes")
        async with db_factory() as db:
            store = ConversationStore(db)
            nodes_a = await store.get_active_summary_nodes(conv_a_id)
            nodes_b = await store.get_active_summary_nodes(conv_b_rec.conversation_id)
        assert len(nodes_a) >= 1
        assert nodes_b == []

    @pytest.mark.asyncio
    async def test_maybe_compact_syncs_in_memory_node_ids_with_canonical_db_rows(
        self, db_factory
    ):
        """Item 1.4: concurrent dedup remaps result.state['nodes'] and XML to canonical DB IDs."""
        sid = "sync-persisted-ids"
        rec = None
        for seq in range(1, 5):
            rec = await TurnRecorder.open(db_factory, sid, "nemotron-test")
            await rec.record_user(f"Turn {seq} docking " + ("ligand " * 140))
            await rec.record_assistant(f"Turn {seq} result pdb_0000000{seq} " + ("pose " * 140))

        # Pre-persist canonical leaf for T1..T2 (as if background coordinator finished first)
        async with db_factory() as db:
            canonical = await ConversationStore(db).record_summary_node(
                rec.conversation_id,
                kind="leaf",
                depth=0,
                min_turn_seq=1,
                max_turn_seq=2,
                content="## Work done\n- Canonical background leaf for T1..T2 (pdb_00000001).",
                token_count=40,
                artifact_refs=["pdb_00000001"],
                node_id="sum_canonical00001",
            )
            await db.commit()

        async with db_factory() as db:
            full_hist = await ConversationStore(db).get_transcript(sid)

        async def _summ(system: str, user: str) -> str:
            return (
                "## Work done\n- Inline duplicate leaf for T1..T2.\n"
                "Expand for details about: raw poses"
            )

        assembler = ContextAssembler(
            "You are Aevom.", config=_WindowModel(context_window=6_000, max_tokens=500)
        )
        res = await maybe_compact(
            assembler,
            {
                "messages": rehydrate_messages(full_hist),
                "compaction": {},  # stale pre-coordinator state
                "findings": [],
                "viewer_state": {},
                "storage_state": {},
                "selections": [],
            },
            _summ,
            recorder=rec,
            model_id="nemotron-test",
            high_water=0.10,
            low_water=0.05,
        )
        assert res is not None
        node_ids = [n["id"] for n in res.state["nodes"]]
        assert canonical["id"] in node_ids
        assert f'id="{canonical["id"]}"' in res.state["content"]

    def test_markdown_formatted_expansion_footers_and_assembler_tool_whitespace_telemetry(self):
        """Items 1.5 & 2.1: markdown footer variants accepted; ToolMessage whitespace sanitized + reported."""
        from api.context.assembler import record_breakdown_on_span
        from api.context.compaction import has_expansion_footer

        for valid in (
            "## Open threads\nExpand for details about: docking poses",
            "## Open threads\n- Expand for details about: docking poses",
            "## Open threads\n* Expand for details about: docking poses",
            "## Open threads\n**Expand for details about:** docking poses",
            "## Open threads\n  - **Expand for details about**: **docking poses**",
        ):
            assert has_expansion_footer(valid), f"Expected valid footer: {valid!r}"

        for invalid in (
            "## Open threads\nExpand for details about:",
            "## Open threads\n**Expand for details about:**",
            "## Open threads\n- Expand for details about:   ",
            "## Work done\n- cut off mid bullet",
        ):
            assert not has_expansion_footer(invalid), f"Expected invalid footer: {invalid!r}"

        # Item 2.1: assembler sanitizes ToolMessage whitespace and records span attribute
        assembler = ContextAssembler(
            "You are Aevom.", config=_WindowModel(context_window=32_000, max_tokens=2_000)
        )
        msgs = [
            HumanMessage(content="Run python script"),
            AIMessage(
                content="Running..." + ("\n" * 500),
                tool_calls=[{"id": "c1", "name": "python_execute", "args": {}}],
            ),
            ToolMessage(
                content="Done." + ("\n" * 600),
                tool_call_id="c1",
                name="python_execute",
            ),
        ]
        assembled = assembler.assemble(
            {
                "messages": msgs,
                "viewer_state": {},
                "storage_state": {},
                "selections": [],
                "findings": [],
            }
        )
        assert assembler.last_report.sanitized_whitespace_chars >= 1_000
        tool_msg_out = next(m for m in assembled if isinstance(m, ToolMessage))
        assert "\n\n\n\n\n" not in str(tool_msg_out.content)

        attrs: dict[str, Any] = {}

        class _Span:
            def set_attribute(self, k, v):
                attrs[k] = v

        record_breakdown_on_span(_Span(), assembler.last_report)
        assert attrs.get("context.sanitized_whitespace_chars", 0) >= 1_000

    @pytest.mark.asyncio
    async def test_in_turn_meta_propagation_subquery_query_precedence_and_responses_anchor(
        self, monkeypatch
    ):
        """Items 2.2, 2.3 & 2.4: in-turn source/finish_reason, query+turn_seq+question, bounds, responses anchor."""
        from api.context.compaction import SummarizerCallOutcome
        from api.context.responses import (
            compact_turn_input,
            degrade_responses_input,
            estimate_responses_input_tokens,
        )
        from api.conversations import (
            reset_transcript_source,
            set_transcript_source,
        )
        from api.tools.session_history import _render_raw_messages

        # Item 2.2: in-turn compaction propagates summary_source & finish_reason
        attempts = 0

        async def _in_turn_meta(system: str, user: str, *, retry_boost: bool = False):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return SummarizerCallOutcome(
                    content="## Progress so far\n- cut off(",
                    finish_reason="length",
                    reasoning_chars=4_000,
                )
            return SummarizerCallOutcome(
                content="## Progress so far\n- Docked 10 analogs cleanly.",
                finish_reason="stop",
                reasoning_chars=0,
            )

        async def _in_turn_summ(system: str, user: str) -> str:
            return (await _in_turn_meta(system, user)).content

        _in_turn_summ.call_with_meta = _in_turn_meta  # type: ignore[attr-defined]

        in_turn_msgs: list[Any] = [HumanMessage(content="Dock 10 analogs", id="u-in-turn")]
        for i in range(10):
            in_turn_msgs.append(
                AIMessage(
                    content=f"Step {i}",
                    tool_calls=[{"id": f"tc_{i}", "name": "vina_dock", "args": {"i": i}}],
                )
            )
            in_turn_msgs.append(
                ToolMessage(
                    content=f"Docked analog {i}: -8.{i} kcal/mol " + ("pose_data " * 250),
                    tool_call_id=f"tc_{i}",
                    name="vina_dock",
                )
            )
        asm = ContextAssembler(
            "You are Aevom.", config=_WindowModel(context_window=8_000, max_tokens=500)
        )
        res = await maybe_compact(
            asm,
            {
                "messages": in_turn_msgs,
                "viewer_state": {},
                "storage_state": {},
                "selections": [],
                "findings": [],
            },
            _in_turn_summ,
        )
        assert res is not None
        assert res.folded_exchanges > 0
        assert res.summary_source == "retry"
        assert res.finish_reason == "stop"

        # Item 2.3: _render_raw_messages keeps tool_calls even when content is non-empty,
        # and query + turn_seq + question keeps the query filter instead of dropping it
        rendered_raw = _render_raw_messages(
            [
                {
                    "turn_seq": 2,
                    "role": "assistant",
                    "content": "Running Vina dock now.",
                    "tool_calls": [{"name": "vina_dock", "args": {}}],
                }
            ]
        )
        assert "tool_calls=vina_dock" in rendered_raw
        assert "Running Vina dock now." in rendered_raw

        transcript_rows = [
            {"turn_seq": 1, "role": "assistant", "content": "Unrelated docking noise " * 40},
            {"turn_seq": 2, "role": "assistant", "content": "Boltz-2 PGK2_209 pLDDT 91.2 ipTM 0.876"},
            {"turn_seq": 3, "role": "assistant", "content": "Unrelated ADMET noise " * 40},
        ]
        tok = set_transcript_source(lambda: transcript_rows)
        seen_subquery_material: list[str] = []

        class _SubClient:
            def complete(self, messages, tools=None, max_tokens=None, disable_thinking=False):
                seen_subquery_material.append(messages[-1]["content"])
                return SimpleNamespace(
                    content="PGK2_209 achieved pLDDT 91.2 and ipTM 0.876 in T2.",
                    finish_reason="stop",
                )

        monkeypatch.setattr("api.llm.get_client", lambda: _SubClient())
        try:
            tool = SearchSessionHistoryTool()
            out = await tool.execute(
                {
                    "query": "Boltz-2",
                    "turn_seq": "T1..T3",
                    "question": "What pLDDT did PGK2_209 get?",
                }
            )
            assert "91.2" in out.data
            assert seen_subquery_material
            assert "Boltz-2 PGK2_209" in seen_subquery_material[0]
            assert "Unrelated docking noise" not in seen_subquery_material[0]
        finally:
            reset_transcript_source(tok)

        # Item 2.4a: _extract_text_statistics skips out-of-bounds Pearson r=999 and grabs 0.42
        extracted = extract_finding(
            "python_execute",
            {"code": "corr()"},
            ToolResult.text("Sentinel Pearson r = 999.0; actual Pearson r = 0.4215, p = 0.008"),
        )
        assert extracted["scalars"]["pearson_r"] == pytest.approx(0.4215)
        assert extracted["scalars"]["p_value"] == pytest.approx(0.008)

        # Item 2.4b: responses.py additive-delta calibration fires when new step pushes over budget
        items = [
            {"role": "system", "content": "You are Aevom."},
            {"role": "user", "content": "Screen ligands"},
            {"type": "function_call", "call_id": "c1", "name": "vina_dock", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "dock result " * 300},
        ]
        prev_h = estimate_responses_input_tokens(items)
        # Append a new step (+400 heuristic tokens) while prior prompt was already dense
        items.append({"type": "function_call", "call_id": "c2", "name": "vina_dock", "arguments": "{}"})
        items.append({"type": "function_call_output", "call_id": "c2", "output": "more results " * 200})
        cur_h = estimate_responses_input_tokens(items)
        assert cur_h > prev_h
        # Prior step reported actual prompt_tokens = prev_h + 1500 (SMILES dense),
        # so additive-delta calibrated total is (prev_h + 1500) + (cur_h - prev_h) = cur_h + 1500.
        # Set available_tokens between cur_h and cur_h + 1400 so degradation ONLY triggers
        # because the additive delta was applied!
        rep = degrade_responses_input(
            items,
            available_tokens=cur_h + 1000,
            tools=None,
            usage_prompt_tokens=prev_h + 1500,
            usage_heuristic_tokens=prev_h,
        )
        assert rep.degraded_messages >= 1
        assert rep.level >= 1

        # Verify compact_turn_input accepts the same additive-delta calibration pair
        compact_items = [
            {"role": "system", "content": "You are Aevom."},
            {"role": "user", "content": "Screen ligands"},
            *[
                entry
                for i in range(8)
                for entry in (
                    {"type": "function_call", "call_id": f"k{i}", "name": "vina_dock", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": f"k{i}", "output": f"pose {i} " * 40},
                )
            ],
        ]
        c_h = estimate_responses_input_tokens(compact_items)

        async def _rollout_summ(system: str, user: str) -> str:
            return "## Progress so far\n- Screened 8 poses."

        updated_summary = await compact_turn_input(
            compact_items,
            None,
            available_tokens=c_h + 1000,
            summarize=_rollout_summ,
            usage_prompt_tokens=c_h + 1500,
            usage_heuristic_tokens=c_h,
        )
        assert updated_summary is not None
        assert updated_summary["exchanges"] >= 1


class TestLiveTraceCompactionFixes:
    """Regression tests for bugs diagnosed from the live PGK2 DEL trace."""

    def test_clip_preserves_expansion_footer_when_body_exceeds_limit(self):
        from api.context.compaction import _clip, has_expansion_footer

        long_body = "\n".join(f"- Detail line {i}: " + ("x" * 70) for i in range(80))
        footer = "Expand for details about: conserved water identification, docking scores"
        clipped = _clip(f"{long_body}\n{footer}", max_tokens=400)

        assert "...[summary cut to its reserved length]" in clipped
        assert has_expansion_footer(clipped)
        assert clipped.endswith(footer)

    def test_post_turn_respect_keep_turns_does_not_fold_just_finished_turn(self):
        """With only [T3, placeholder] remaining, post-turn compaction must keep T3 verbatim."""
        model = _WindowModel(context_window=60_000, max_tokens=4_000)
        msgs = [
            HumanMessage(content="what happened?", additional_kwargs={"turn_seq": 3}),
            AIMessage(content="Docking batch 2 " + ("C1=CC=CC=C1 " * 4000)),
            HumanMessage(content="[next turn placeholder]", additional_kwargs={"turn_seq": 4}),
        ]
        asm = ContextAssembler("System prompt", config=model)
        # Proactive post-turn compaction passes respect_keep_turns=True
        plan = asm.plan_compaction(
            {"messages": msgs},
            high_water=0.65,
            low_water=0.55,
            keep_turns=2,
            keep_exchanges=6,
            summary_reserve=2_048,
            respect_keep_turns=True,
        )
        assert plan is None

    def test_usage_anchor_turn_scale_removes_calibrated_cost_when_folding_dense_turn(self):
        """Folding a SMILES-dense turn removes its proportional overrun instead of leaving a phantom offset."""
        model = _WindowModel(context_window=100_000, max_tokens=16_000)
        msgs = [
            HumanMessage(content="Dock batch 1", additional_kwargs={"turn_seq": 1}),
            AIMessage(content="C1=CC=CC=C1 " * 6_000),
            HumanMessage(content="Next step", additional_kwargs={"turn_seq": 2}),
            AIMessage(content="ok"),
            HumanMessage(content="Continue", additional_kwargs={"turn_seq": 3}),
        ]
        asm = ContextAssembler("System prompt", config=model)
        # Anchor reports ~2x real tokens due to SMILES density in T1
        state = {
            "messages": msgs,
            "usage_anchor": {
                "prompt_tokens": 74_000,
                "heuristic_tokens": 30_000,
                "tool_tokens": 0,
            },
        }
        plan = asm.plan_compaction(
            state,
            high_water=0.85,
            low_water=0.55,
            keep_turns=1,
            keep_exchanges=6,
            summary_reserve=2_048,
        )
        assert plan is not None
        assert [t.user.additional_kwargs["turn_seq"] for t in plan.fold_turns] == [1]
        # After folding dense T1, estimated_tokens_after must drop well below low_water
        # (without leaving a +44k phantom offset that would force folding T2 as well).
        assert plan.estimated_tokens_after < 0.55 * plan.budget_tokens

    def test_mid_turn_emergency_folds_bloated_current_exchanges_before_evicting_recent_task_turn(
        self,
    ):
        """Reproduces T3 iter 7: 6 bloated current exchanges fold down to 2 before evicting T2's task."""
        model = _WindowModel(context_window=32_000, max_tokens=4_000)
        msgs = [
            HumanMessage(
                content="Dock the ENTIRE DEL library into pdb_21a32eee.",
                additional_kwargs={"turn_seq": 2},
            ),
            AIMessage(content="Started batch 1."),
            HumanMessage(content="what happened?", additional_kwargs={"turn_seq": 3}),
        ]
        # Exactly KEEP_RECENT_EXCHANGES (6) huge SMILES exchanges in Turn 3 (~25k > 0.85 * 26k)
        for idx in range(6):
            cid = f"c_{idx}"
            msgs.append(
                AIMessage(
                    content=f"Batch {idx}",
                    tool_calls=[{"id": cid, "name": "dock_library", "args": {"smiles": ["C1=CC=CC=C1"] * 200}}],
                )
            )
            msgs.append(
                ToolMessage(content="Docked " + ("x" * 10_000), tool_call_id=cid, name="dock_library")
            )

        asm = ContextAssembler("System prompt", config=model)
        plan = asm.plan_compaction(
            {"messages": msgs},
            high_water=0.85,
            low_water=0.55,
            keep_turns=2,
            keep_exchanges=6,
            summary_reserve=2_048,
        )
        assert plan is not None
        # Must fold bloated T3 exchanges first and keep T2 verbatim!
        assert len(plan.fold_exchanges) >= 2
        assert len(plan.fold_exchanges) <= 4  # leaves at least 2 recent exchanges
        assert plan.fold_turns == []


