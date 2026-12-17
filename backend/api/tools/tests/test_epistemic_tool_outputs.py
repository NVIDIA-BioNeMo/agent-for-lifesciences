# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for PR #1: epistemic tool outputs, deliverable guards, and streaming fix."""

from __future__ import annotations

import base64
import io
import json
from typing import Annotated, Any, TypedDict
from unittest.mock import AsyncMock

import numpy as np
import pytest
from api.criteria import evaluate_criteria
from api.graph.streaming import stream_graph
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.service import DataStorageService
from api.tools._structure_summary import (
    boltz_pose_diagnostics,
    format_boltz_pose_diagnostics,
    format_genmol_pool_stats,
    genmol_pool_stats,
)
from api.tools.base import ContentType, ToolResult, _session_id_ctx, _storage_ctx
from api.tools.plip import PlipInteractionsTool
from api.tools.probe_grid import ProbeGridTool
from api.tools.pubchem import VisualizeSdfTool
from api.tools.submit_artifact import SubmitArtifactTool
from api.tools.visualization import VisualizePdbTool
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

SAMPLE_PDB = """\
ATOM      1  N   ALA A  10       0.000   0.000   0.000  1.00 20.00           N
ATOM      2  CA  ALA A  10       1.458   0.000   0.000  1.00 20.00           C
ATOM      3  C   ALA A  10       2.009   1.420   0.000  1.00 20.00           C
ATOM      4  O   ALA A  10       1.251   2.390   0.000  1.00 20.00           O
ATOM      5  NE2 HIS A  20       5.000   0.000   0.000  1.00 20.00           N
ATOM      6  CA  HIS A  20       6.200   0.500   0.000  1.00 20.00           C
ATOM      7  CG  PHE A  30       5.500   3.500   0.000  1.00 20.00           C
HETATM    8  C1  LIG L   1       3.000   1.000   0.000  1.00 15.00           C
HETATM    9  O1  LIG L   1       4.200   1.000   0.000  1.00 15.00           O
HETATM   10  O   HOH A 101      10.000  10.000  10.000  1.00 30.00           O
END
"""

SAMPLE_SDF = """\
ethanol
  test

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.5000    1.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
M  END
$$$$
"""


def _make_mmcif(prot_coords: list[tuple[str, str, str, str, tuple[float, float, float]]], lig_coords: list[tuple[str, str, tuple[float, float, float]]]) -> str:
    lines = [
        "data_model",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
    ]
    idx = 1
    for resname, chain, resseq, atom_name, (x, y, z) in prot_coords:
        el = atom_name[0]
        lines.append(f"ATOM {idx} {el} {atom_name} {resname} {chain} {resseq} {x:.3f} {y:.3f} {z:.3f}")
        idx += 1
    for atom_name, el, (x, y, z) in lig_coords:
        lines.append(f"HETATM {idx} {el} {atom_name} LIG L1 1 {x:.3f} {y:.3f} {z:.3f}")
        idx += 1
    return "\n".join(lines) + "\n"


@pytest.fixture
def storage():
    return DataStorageService(repository=InMemoryDataArtifactRepository())


class TestViewerHumanOnlyAndDigests:
    def test_default_tool_result_explains_viewer_is_for_human(self):
        pdb_msg = ToolResult.pdb_3d("ATOM", label="Target").to_tool_response()
        sdf_msg = ToolResult.sdf_3d("MOL", label="Frag").to_tool_response()
        assert "human user" in pdb_msg
        assert "cannot see the rendered pixels" in pdb_msg
        assert "python_execute" in pdb_msg
        assert "human user" in sdf_msg
        assert "cannot see the rendered pixels" in sdf_msg
        assert "aevom.load_rdkit_mol" in sdf_msg

    @pytest.mark.asyncio
    async def test_visualize_pdb_emits_digest_and_inspection_guidance(self, storage):
        ref = await storage.store("pdb", SAMPLE_PDB.encode(), metadata={})
        tool = VisualizePdbTool()
        token = _storage_ctx.set(storage)
        try:
            result = await tool.execute({"pdb_ref": ref, "label": "Pocket"})
        finally:
            _storage_ctx.reset(token)

        text = result.to_tool_response()
        assert "human user" in text
        assert "cannot see the rendered pixels" in text
        assert "A (3 res)" in text
        assert "LIG(L:1, 2 heavy)" in text
        assert "1 waters" in text
        assert f"structure_query(pdb_ref='{ref}'" in text
        assert f"aevom.load_pdb_structure('{ref}')" in text

    @pytest.mark.asyncio
    async def test_visualize_sdf_emits_digest_and_inspection_guidance(self, storage):
        ref = await storage.store("sdf", SAMPLE_SDF.encode(), metadata={"smiles": "CCO"})
        tool = VisualizeSdfTool()
        token = _storage_ctx.set(storage)
        try:
            result = await tool.execute({"sdf_ref": ref, "label": "Ethanol"})
        finally:
            _storage_ctx.reset(token)

        text = result.to_tool_response()
        assert "human user" in text
        assert "SMILES=CCO" in text
        assert "3 heavy atoms (C2 O1)" in text
        assert f"aevom.load_rdkit_mol('{ref}')" in text


class TestBoltzPoseDiagnostics:
    def test_rigid_rotation_reports_zero_spread_and_contacts(self):
        prot = [
            ("ALA", "A", "10", "CA", (0.0, 0.0, 0.0)),
            ("HIS", "A", "20", "CA", (5.0, 0.0, 0.0)),
            ("PHE", "A", "30", "CA", (0.0, 5.0, 0.0)),
            ("VAL", "A", "40", "CA", (0.0, 0.0, 5.0)),
        ]
        lig = [("C1", "C", (2.0, 2.0, 0.5)), ("O1", "O", (3.2, 2.0, 0.5))]
        cif1 = _make_mmcif(prot, lig)

        # Rotate 90 deg about Z and translate by (+10, -5, +3)
        def rot90(pt):
            x, y, z = pt
            return (-y + 10.0, x - 5.0, z + 3.0)

        prot2 = [(r, c, s, a, rot90(p)) for r, c, s, a, p in prot]
        lig2 = [(a, e, rot90(p)) for a, e, p in lig]
        cif2 = _make_mmcif(prot2, lig2)

        diag = boltz_pose_diagnostics([cif1, cif2], ligand_chains=["L1"])
        assert diag["median_ligand_rmsd"] == pytest.approx(0.0, abs=1e-2)
        assert diag["nearest_residues"][0]["residue"] in ("ALA10", "HIS20", "PHE30")

    def test_drifted_sample_warns_about_high_spread(self):
        prot = [
            ("ALA", "A", "10", "CA", (0.0, 0.0, 0.0)),
            ("HIS", "A", "20", "CA", (5.0, 0.0, 0.0)),
            ("PHE", "A", "30", "CA", (0.0, 5.0, 0.0)),
            ("VAL", "A", "40", "CA", (0.0, 0.0, 5.0)),
        ]
        lig1 = [("C1", "C", (2.0, 2.0, 0.5)), ("O1", "O", (3.2, 2.0, 0.5))]
        lig2 = [("C1", "C", (7.0, 2.0, 0.5)), ("O1", "O", (8.2, 2.0, 0.5))]
        diag = boltz_pose_diagnostics(
            [_make_mmcif(prot, lig1), _make_mmcif(prot, lig2)], ligand_chains=["L1"]
        )
        assert diag["median_ligand_rmsd"] == pytest.approx(5.0, abs=1e-2)
        rendered = format_boltz_pose_diagnostics(diag)
        assert "high pose spread" in rendered
        assert "plip_interactions" in rendered


class TestPlipAndProbeGridAndGenMolDigests:
    @pytest.mark.asyncio
    async def test_plip_persists_contact_points_json_ref(self, storage):
        pdb_ref = await storage.store("pdb", SAMPLE_PDB.encode(), metadata={})
        tool = PlipInteractionsTool()
        tool._storage = storage

        async def fake_call(*_args, **_kwargs):
            return {
                "success": True,
                "structures": [
                    {
                        "name": pdb_ref,
                        "cofactors": [],
                        "designated": "LIG:L:1",
                        "designation_reason": "only ligand",
                        "warnings": [],
                        "fingerprint": ["A:20:HIS:hbond"],
                        "ligands": [
                            {
                                "identifier": "LIG:L:1",
                                "smiles": "CO",
                                "num_interactions": 1,
                                "interactions": [
                                    {
                                        "family": "hbond",
                                        "label": "hydrogen bond",
                                        "chain": "A",
                                        "residue_number": 20,
                                        "residue_name": "HIS",
                                        "key": "A:20:HIS:hbond",
                                        "detail": {"dist_d-a": 2.9},
                                    }
                                ],
                                "residues": [
                                    {
                                        "chain": "A",
                                        "residue_number": 20,
                                        "residue_name": "HIS",
                                        "families": ["hbond"],
                                    }
                                ],
                            }
                        ],
                    }
                ],
                "consensus": {
                    "total_structures": 1,
                    "threshold": 0.5,
                    "conserved": [
                        {
                            "key": "A:20:HIS:hbond",
                            "chain": "A",
                            "residue_number": 20,
                            "residue_name": "HIS",
                            "family": "hbond",
                            "count": 1,
                            "total": 1,
                        }
                    ],
                    "variable": [],
                },
                "consensus_residues": [
                    {"chain": "A", "residue_number": 20, "residue_name": "HIS"}
                ],
                "class_fingerprint": ["A:20:hbond"],
                "contact_points": {"A:20:hbond": [4.2, 1.0, 0.0]},
            }

        tool._call_service = fake_call
        result = await tool.execute({"structure_refs": [pdb_ref]})
        assert result.content_type is ContentType.TEXT
        json_ref = result.metadata["json_ref"]
        assert json_ref.startswith("json_")
        assert json_ref in result.data
        assert "1 3D contact_points" in result.data
        stored = json.loads((await storage.retrieve(json_ref)).decode())
        assert stored["contact_points"] == {"A:20:hbond": [4.2, 1.0, 0.0]}

    @pytest.mark.asyncio
    async def test_probe_grid_annotates_minima_and_stores_json(self, storage):
        pdb_ref = await storage.store("pdb", SAMPLE_PDB.encode(), metadata={})
        tool = ProbeGridTool()
        tool._storage = storage

        buf = io.BytesIO()
        np.savez_compressed(buf, data=np.zeros((1, 3, 3, 3), dtype=np.float32))
        b64 = base64.b64encode(buf.getvalue()).decode()

        async def fake_call(*_args, **_kwargs):
            return {
                "success": True,
                "npz_base64": b64,
                "probes": ["O_A"],
                "origin": [3.0, -1.0, -1.0],
                "spacing": 0.5,
                "shape": [3, 3, 3],
                "minima": [
                    {
                        "probe": "O_A",
                        "family": "Acceptor",
                        "x": 3.5,
                        "y": 0.0,
                        "z": 0.0,
                        "energy": -1.25,
                    }
                ],
                "num_receptor_atoms": 7,
                "num_template_typed": 7,
            }

        tool._call_service = fake_call
        result = await tool.execute({"receptor_pdb_ref": pdb_ref, "center": [3.5, 0.0, 0.0]})
        msg = result.to_tool_response()
        assert "HIS20(A):NE2" in msg
        assert "burial=" in msg
        jref = result.metadata["minima_json_ref"]
        assert jref in msg
        payload = json.loads((await storage.retrieve(jref)).decode())
        assert payload["minima"][0]["nearest_contacts"][0]["residue"] == "HIS20"

    def test_genmol_pool_stats_warns_when_barely_grown(self):
        ranked = [("CCO", 0.6), ("CCCO", 0.55), ("CCCCO", 0.5)]
        stats = genmol_pool_stats(ranked, safe_input="CC.[*{5-10}]")
        line = format_genmol_pool_stats(stats, "QED")
        assert "3 unique / 3 total" in line
        assert "heavy atoms min=3, median=4, max=5" in line
        assert "Warning:" in line


class TestCriteriaAliasesAndDeliverableGuards:
    def test_objective_direction_aliases_accepted(self):
        verdicts, problems = evaluate_criteria(
            [
                {
                    "name": "cyp3a4",
                    "value": 0.25,
                    "baseline": 0.41,
                    "threshold": 0.1,
                    "direction": "decrease",
                },
                {
                    "name": "solubility",
                    "value": -3.0,
                    "baseline": -4.0,
                    "threshold": 0.5,
                    "direction": "increase",
                },
            ]
        )
        assert problems == []
        assert all(v.passed for v in verdicts)

    @pytest.mark.asyncio
    async def test_submit_artifact_rejects_mmcif_for_smiles_deliverable(self, storage):
        mmcif_ref = await storage.store("mmcif", b"data_model\n_atom_site.id 1\n", metadata={})
        tool = SubmitArtifactTool()
        st_tok = _storage_ctx.set(storage)
        sid_tok = _session_id_ctx.set("s1")
        try:
            res = await tool.execute(
                {
                    "artifact_ref": mmcif_ref,
                    "label": "solution.smi",
                    "criteria": [{"name": "mw", "value": 350, "max": 600}],
                }
            )
        finally:
            _storage_ctx.reset(st_tok)
            _session_id_ctx.reset(sid_tok)
        assert res.content_type is ContentType.ERROR
        assert "not a SMILES string" in res.data

    @pytest.mark.asyncio
    async def test_submit_artifact_rejects_protein_sequence_as_smiles(self, storage):
        seq = "VGSLNCIVAVSQNMGIGKNGDLPWPPLRNEFRYFQRMTTTSSVEGKQNLVIMGKKTWFSI"
        ref = await storage.store("smiles", seq.encode(), metadata={})
        tool = SubmitArtifactTool()
        st_tok = _storage_ctx.set(storage)
        sid_tok = _session_id_ctx.set("s1")
        try:
            res = await tool.execute({"artifact_ref": ref, "label": "best candidate"})
        finally:
            _storage_ctx.reset(st_tok)
            _session_id_ctx.reset(sid_tok)
        assert res.content_type is ContentType.ERROR
        assert "protein amino-acid sequence" in res.data

    @pytest.mark.asyncio
    async def test_submit_artifact_rejects_python_syntax_error(self, storage):
        bad_py = 'def check_pharmacophore(s):\n    x = "C\\N"\n    return True\n'
        tool = SubmitArtifactTool()
        st_tok = _storage_ctx.set(storage)
        sid_tok = _session_id_ctx.set("s1")
        try:
            res = await tool.execute({"content": bad_py, "label": "solution.py"})
        finally:
            _storage_ctx.reset(st_tok)
            _session_id_ctx.reset(sid_tok)
        assert res.content_type is ContentType.ERROR
        assert "Python syntax error" in res.data

    @pytest.mark.asyncio
    async def test_submit_artifact_accepts_valid_python(self, storage):
        good_py = 'def check_pharmacophore(s: str) -> bool:\n    return bool(s)\n'
        tool = SubmitArtifactTool()
        st_tok = _storage_ctx.set(storage)
        sid_tok = _session_id_ctx.set("s1")
        try:
            res = await tool.execute({"content": good_py, "label": "solution.py"})
        finally:
            _storage_ctx.reset(st_tok)
            _session_id_ctx.reset(sid_tok)
        assert res.content_type is ContentType.TEXT


class _MiniGraphState(TypedDict):
    messages: Annotated[list[Any], add_messages]


class TestStreamingUnregisteredToolDrain:
    @pytest.mark.asyncio
    async def test_unregistered_tool_call_does_not_freeze_iterations_or_drop_final_text(
        self, monkeypatch, storage
    ):
        """Regression test for ab9fe732: calling a withheld tool left its id in outer_tool_ids."""
        from langchain_core.tools import tool as lc_tool

        @lc_tool
        def real_tool(x: str) -> str:
            """Return x echoed."""
            return f"echo:{x}"

        # Build a minimal LangGraph matching agent -> tools -> agent -> END
        # using a fake chat model that emits:
        #   step 1: call unregistered 'fetch_protein_sequence'
        #   step 2: call registered 'real_tool'
        #   step 3: final prose response
        from langchain_core.language_models.chat_models import BaseChatModel
        from langchain_core.messages import AIMessageChunk
        from langchain_core.outputs import (
            ChatGeneration,
            ChatGenerationChunk,
            ChatResult,
        )

        class FakeScriptedLLM(BaseChatModel):
            step: int = 0

            @property
            def _llm_type(self) -> str:
                return "fake"

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                self.step += 1
                if self.step == 1:
                    msg = AIMessage(
                        content="",
                        tool_calls=[{"id": "call_bad_1", "name": "fetch_protein_sequence", "args": {}}],
                    )
                elif self.step == 2:
                    msg = AIMessage(
                        content="",
                        tool_calls=[{"id": "call_good_2", "name": "real_tool", "args": {"x": "ok"}}],
                    )
                else:
                    msg = AIMessage(content="Final verified answer after recovery.")
                return ChatResult(generations=[ChatGeneration(message=msg)])

            async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
                res = self._generate(messages)
                msg = res.generations[0].message
                if msg.tool_calls:
                    yield ChatGenerationChunk(
                        message=AIMessageChunk(
                            content="",
                            tool_call_chunks=[
                                {
                                    "name": tc["name"],
                                    "args": json.dumps(tc["args"]),
                                    "id": tc["id"],
                                    "index": idx,
                                }
                                for idx, tc in enumerate(msg.tool_calls)
                            ],
                        )
                    )
                else:
                    yield ChatGenerationChunk(message=AIMessageChunk(content=msg.content))

        llm = FakeScriptedLLM()
        tool_node = ToolNode([real_tool])

        async def agent(state: _MiniGraphState):
            resp = await llm.ainvoke(state["messages"])
            return {"messages": [resp]}

        def route(state: _MiniGraphState):
            last = state["messages"][-1]
            return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

        g = StateGraph(_MiniGraphState)
        g.add_node("agent", agent)
        g.add_node("tools", tool_node)
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
        g.add_edge("tools", "agent")
        compiled = g.compile()

        # Stub backend state refresh & viewer state so stream_graph runs offline
        monkeypatch.setattr(
            "api.graph.streaming.refresh_state_from_backends",
            AsyncMock(return_value={}),
        )
        monkeypatch.setattr(
            "api.tools.viewer_state.set_viewer_state",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(
            "api.context.coordinator.get_session_usage_anchor",
            lambda *a, **kw: None,
        )

        events = []
        async for ev in stream_graph(
            compiled,
            system_prompt="sys",
            conversation_history=[{"role": "user", "content": "hi"}],
            viewer_state=None,
            session_id="sess-1",
            storage=storage,
            request_id="req-1",
            db_session_factory=None,
        ):
            events.append(ev)

        content = "".join(e.get("content", "") for e in events)
        tool_ends = [e["tool_call_end"] for e in events if "tool_call_end" in e]
        iterations = [e["iteration"] for e in events if "iteration" in e]

        assert "Final verified answer after recovery." in content
        assert max(iterations) == 2
        assert any(t["name"] == "fetch_protein_sequence" and t["success"] is False for t in tool_ends)
        assert any(t["name"] == "real_tool" and t["success"] is True for t in tool_ends)


class TestFragmentAssemblyHardening:
    def test_boltz2_auto_captures_affinity_and_drift_into_candidate_ledger(self):
        from api.conversations.candidates import capture_from_result, is_lower_better
        from api.tools.base import ToolResult

        assert is_lower_better("log_ic50_um") is True
        assert is_lower_better("boltz_fragment_rmsd_max") is True

        fake_result = ToolResult.data_reference(
            reference="mmcif_abcd1234",
            data_type="mmcif",
            message="ok",
            metadata={
                "source": "boltz2",
                "affinity_ligand_smiles": "c1ccc(-c2ccc(C(=O)N)cc2)cc1",
                "affinity_log_ic50_um": -1.42,
                "affinity_pic50": 7.42,
                "affinity_ic50_um": 0.038,
                "affinity_binding_probability": 0.91,
                "confidence_score": 0.95,
                "diffusion_samples": 10,
                "constraint_count": 1,
                "outputs": {"structure": "mmcif_abcd1234"},
                "boltz_fragment_drift": {
                    "max_fragment_rmsd": 1.18,
                    "all_within_2A": True,
                },
            },
        )
        rows = capture_from_result("boltz2", fake_result)
        assert len(rows) == 1
        row = rows[0]
        assert row["smiles"] == "c1ccc(-c2ccc(C(=O)N)cc2)cc1"
        assert row["scores"]["log_ic50_um"] == pytest.approx(-1.42)
        assert row["scores"]["pic50"] == pytest.approx(7.42)
        assert row["scores"]["boltz_binding_probability"] == pytest.approx(0.91)
        assert row["scores"]["boltz_fragment_rmsd_max"] == pytest.approx(1.18)
        assert "mmcif=mmcif_abcd1234" in (row["notes"] or "")

    @pytest.mark.asyncio
    async def test_submit_artifact_echoes_smiles_and_blocks_stale_ref_mismatch(self):
        from api.tools.base import ContentType
        from api.tools.submit_artifact import SubmitArtifactTool

        storage = DataStorageService(repository=InMemoryDataArtifactRepository())
        stale_ref = await storage.store(
            data_type="smiles",
            content=b"O=C1NC(=O)c2cccc3cccc1c23",
            metadata={"source": "genmol"},
        )
        tool = SubmitArtifactTool()
        tool._storage = storage

        # Stale ref disagrees with SMILES explicitly claimed in label -> refused
        bad = await tool.execute(
            {
                "artifact_ref": stale_ref,
                "label": "Best candidate: Cc1ccccc1CN2C(=O)c3cccc4cccc(c34)C2=O",
            }
        )
        assert bad.content_type is ContentType.ERROR
        assert "actually stores SMILES 'O=C1NC(=O)c2cccc3cccc1c23'" in bad.to_tool_response()
        assert "Cc1ccccc1CN2C(=O)c3cccc4cccc(c34)C2=O" in bad.to_tool_response()

        # Fragment-context mention ('grown from c1ccccc1') should NOT trigger false positive
        good_ref = await storage.store(
            data_type="smiles",
            content=b"Cc1cc(C(=O)NCCc2ccccc2)c(C)cc1O",
            metadata={},
        )
        ok = await tool.execute(
            {
                "artifact_ref": good_ref,
                "label": "Optimized lead",
                "notes": "Grown from fragment (c1ccccc1) into hinge pocket.",
            }
        )
        assert ok.content_type is not ContentType.ERROR
        assert "Submitted SMILES: Cc1cc(C(=O)NCCc2ccccc2)c(C)cc1O" in ok.to_tool_response()

