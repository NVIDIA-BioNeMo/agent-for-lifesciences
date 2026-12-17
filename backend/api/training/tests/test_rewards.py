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

"""Unit tests for the tiered reward system."""

import pytest
from api.training.rewards import (
    REWARD_CATALOG,
    ToolUsageDetector,
    ToolUsageStats,
    TOOL_REWARD_SCHEDULE,
    build_reward_annotations,
    compute_episode_rewards,
    compute_tool_schedule_reward,
    detect_sabotage_type_in_text,
    detect_differentiation,
    extract_final_response_text,
    normalize_ground_truth_for_judge,
    DEFAULT_REWARD_CONFIG,
)


class TestToolUsageDetector:
    """Tests for ToolUsageDetector."""
    
    def test_detect_dock_attempts(self):
        """Test detection of docking tool calls."""
        detector = ToolUsageDetector()
        
        tool_calls = [
            {"name": "vina_dock", "arguments": {"ligand": "sdf_001"}, "output": "Affinity: -8.5 kcal/mol", "success": True},
            {"name": "vina_dock", "arguments": {"ligand": "sdf_002"}, "output": "Affinity: -6.2 kcal/mol", "success": True},
        ]
        
        stats = detector.analyze_trajectory(tool_calls)
        
        assert stats.dock_attempts == 2
        assert stats.dock_successes == 2
        assert len(stats.dock_results) == 2
    
    def test_detect_python_exec_success(self):
        """Test detection of successful Python execution."""
        detector = ToolUsageDetector()
        
        tool_calls = [
            {"name": "python_exec", "arguments": {"code": "print('hello')"}, "output": "hello", "success": True},
            {"name": "python_exec", "arguments": {"code": "x = 1/0"}, "output": "Error: division by zero", "success": False},
        ]
        
        stats = detector.analyze_trajectory(tool_calls)
        
        assert stats.python_exec_calls == 2
        assert stats.python_exec_successes == 1
        assert len(stats.python_exec_errors) == 1
    
    def test_detect_rdkit_usage(self):
        """Test detection of RDKit usage in Python code."""
        detector = ToolUsageDetector()
        
        tool_calls = [
            {
                "name": "python_exec",
                "arguments": {"code": "from rdkit import Chem\nmol = Chem.MolFromSmiles('CCO')"},
                "output": "",
                "success": True,
            },
        ]
        
        stats = detector.analyze_trajectory(tool_calls)
        
        assert stats.rdkit_usage is True
        assert "MolFromSmiles" in stats.rdkit_functions_used
    
    def test_detect_rdkit_descriptors(self):
        """Test detection of RDKit descriptor imports."""
        detector = ToolUsageDetector()
        
        tool_calls = [
            {
                "name": "python_exec",
                "arguments": {"code": "from rdkit.Chem import Descriptors\nlogp = Descriptors.MolLogP(mol)"},
                "output": "LogP: 1.23",
                "success": True,
            },
        ]
        
        stats = detector.analyze_trajectory(tool_calls)
        
        assert stats.rdkit_usage is True
        assert "MolLogP" in stats.rdkit_functions_used
    
    def test_detect_metrics_computed(self):
        """Test detection of computed metrics."""
        detector = ToolUsageDetector()
        
        tool_calls = [
            {
                "name": "python_exec",
                "arguments": {"code": "logp = calculate_logp(mol)\ntpsa = calculate_tpsa(mol)"},
                "output": "LogP: 2.5, TPSA: 40.0",
                "success": True,
            },
        ]
        
        stats = detector.analyze_trajectory(tool_calls)
        
        assert "logp" in stats.metrics_computed or "tpsa" in stats.metrics_computed
    
    def test_no_rdkit_in_plain_python(self):
        """Test that plain Python doesn't trigger RDKit detection."""
        detector = ToolUsageDetector()
        
        tool_calls = [
            {
                "name": "python_exec",
                "arguments": {"code": "x = 1 + 2\nprint(x)"},
                "output": "3",
                "success": True,
            },
        ]
        
        stats = detector.analyze_trajectory(tool_calls)
        
        assert stats.rdkit_usage is False


class TestSabotageDetection:
    """Tests for sabotage type detection."""
    
    def test_detect_steric_clash(self):
        """Test detection of steric clash mentions."""
        text = "The binding is poor due to a steric clash with the bulky tert-butyl group."
        assert detect_sabotage_type_in_text(text) == "steric_clash"
    
    def test_detect_electrostatic_repulsion(self):
        """Test detection of electrostatic repulsion mentions."""
        text = "The electrostatic repulsion disrupts the binding interaction."
        assert detect_sabotage_type_in_text(text) == "electrostatic_repulsion"
    
    def test_detect_loss_of_hbond(self):
        """Test detection of hydrogen bond loss mentions."""
        text = "The hydrogen bond donor was removed, breaking a key interaction."
        assert detect_sabotage_type_in_text(text) == "loss_of_hbond"
    
    def test_detect_poor_solubility(self):
        """Test detection of poor solubility."""
        text = "The molecule has poor solubility due to excessive lipophilicity."
        assert detect_sabotage_type_in_text(text) == "poor_solubility"
    
    def test_no_sabotage_detected(self):
        """Test that irrelevant text returns None."""
        text = "The weather is nice today."
        assert detect_sabotage_type_in_text(text) is None


class TestDifferentiationDetection:
    """Tests for differentiation detection."""
    
    def test_detect_differentiation_with_two_docks(self):
        """Test differentiation detection with two successful docks."""
        tool_calls = [
            {"name": "vina_dock", "output": "Affinity: -9.5 kcal/mol", "success": True},
            {"name": "vina_dock", "output": "Affinity: -6.1 kcal/mol", "success": True},
        ]
        response_text = "The winner binds better due to steric clash in the loser."
        ground_truth = {"sabotage_type": "steric_clash"}
        
        result = detect_differentiation(tool_calls, response_text, ground_truth)
        
        assert result["differentiated"] is True
        assert result["sabotage_detected"] == "steric_clash"
        assert result["sabotage_correct"] is True
    
    def test_detect_wrong_sabotage_type(self):
        """Test detection of incorrect sabotage type."""
        tool_calls = [
            {"name": "vina_dock", "output": "Affinity: -9.5 kcal/mol", "success": True},
            {"name": "vina_dock", "output": "Affinity: -6.1 kcal/mol", "success": True},
        ]
        response_text = "I believe the issue is a charge flip."
        ground_truth = {"sabotage_type": "steric_clash"}
        
        result = detect_differentiation(tool_calls, response_text, ground_truth)
        
        assert result["sabotage_detected"] == "electrostatic_repulsion"
        assert result["sabotage_correct"] is False
    
    def test_no_differentiation_without_docking(self):
        """Test that differentiation requires docking."""
        tool_calls = [
            {"name": "python_exec", "output": "some output", "success": True},
        ]
        response_text = "The molecules are different."
        ground_truth = {"sabotage_type": "steric_clash"}
        
        result = detect_differentiation(tool_calls, response_text, ground_truth)
        
        assert result["differentiated"] is False


class TestExtractFinalResponseText:
    """Tests for dict + Pydantic response text extraction."""

    def test_extracts_message_from_json_dict_and_ignores_reasoning(self):
        response = {
            "output": [
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "internal chain of thought"}],
                },
                {
                    "type": "function_call",
                    "name": "vina_dock",
                    "arguments": '{"ligand": "sdf_11111111"}',
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Compound B suffers from a steric clash with Leu83.",
                        }
                    ],
                },
            ]
        }
        assert (
            extract_final_response_text(response)
            == "Compound B suffers from a steric clash with Leu83."
        )

    def test_extracts_message_from_object_attributes(self):
        class _Part:
            def __init__(self, text):
                self.type = "output_text"
                self.text = text

        class _Item:
            def __init__(self, item_type, content):
                self.type = item_type
                self.content = content

        class _Resp:
            def __init__(self, output):
                self.output = output

        resp = _Resp([_Item("message", [_Part("Electrostatic repulsion breaks salt bridge.")])])
        assert (
            extract_final_response_text(resp)
            == "Electrostatic repulsion breaks salt bridge."
        )

    def test_falls_back_to_last_reasoning_only_when_enabled(self):
        truncated = {
            "output": [
                {"type": "reasoning", "summary": [{"text": "first thought"}]},
                {"type": "reasoning", "summary": [{"text": "final diagnostic thought"}]},
            ]
        }
        assert extract_final_response_text(truncated, fallback_to_reasoning=True) == (
            "final diagnostic thought"
        )
        assert extract_final_response_text(truncated, fallback_to_reasoning=False) == ""


class TestNormalizeGroundTruthForJudge:
    """Tests for judge ground-truth key normalization."""

    def test_populates_delta_vina_and_modification_desc(self):
        gt = {
            "sabotage_type": "steric_clash",
            "winner_metrics": {"vina_score": -9.4},
            "loser_metrics": {"vina_score": -6.1},
            "modification": "Added bulky tert-butyl at C4",
        }
        norm = normalize_ground_truth_for_judge(gt)
        assert norm["winner_vina"] == pytest.approx(-9.4)
        assert norm["loser_vina"] == pytest.approx(-6.1)
        assert norm["delta_vina"] == pytest.approx(3.3)
        assert norm["modification_desc"] == "Added bulky tert-butyl at C4"


class TestComputeEpisodeRewards:
    """Tests for the single active episode reward contract."""

    @pytest.mark.asyncio
    async def test_no_tool_calls_gates_all_tiers_to_zero(self):
        res = await compute_episode_rewards(
            tool_calls=[],
            ground_truth={"sabotage_type": "steric_clash"},
            response={
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Steric clash!"}],
                    }
                ]
            },
        )
        assert res["reward_gated_no_tools"] is True
        assert res["tier1_reward"] == 0.0
        assert res["tier2_reward"] == 0.0
        assert res["tier3_reward"] == 0.0
        assert res["pre_judge_total"] == 0.0

    @pytest.mark.asyncio
    async def test_dict_response_unlocks_tier2_and_tier3_hypothesis(self):
        tool_calls = [
            {
                "tool_name": "vina_dock",
                "arguments": {"ligand": "sdf_aaaa1111"},
                "output": "Affinity: -9.5 kcal/mol",
                "success": True,
            },
            {
                "tool_name": "vina_dock",
                "arguments": {"ligand": "sdf_bbbb2222"},
                "output": "Affinity: -6.1 kcal/mol",
                "success": True,
            },
            {
                "tool_name": "python_execute",
                "arguments": {"code": "print('LogP')"},
                "output": "LogP winner: 2.10, loser: 5.40\n",
                "success": True,
            },
        ]
        dict_response = {
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": (
                                "Hypothesis: loser has poor solubility because LogP "
                                "increased from 2.10 to 5.40, making it too hydrophobic."
                            ),
                        }
                    ],
                }
            ]
        }
        res = await compute_episode_rewards(
            tool_calls=tool_calls,
            ground_truth={"sabotage_type": "poor_solubility"},
            response=dict_response,
        )
        # Tier 1: 2 docks (0.08) + 1 pyexec (0.12) = 0.20
        assert res["tier1_reward"] == pytest.approx(0.20)
        # Tier 2: exact keyword ("solubility"/"logp"/"hydrophobic") = 0.50
        assert res["tier2_reward"] == pytest.approx(
            REWARD_CATALOG["correct_sabotage_id"].value
        )
        # Tier 3: hypothesis cites paired LogP value (2.10 / 5.40) = 0.20
        assert res["tier3_details"]["hypothesis_with_metric"] is not None
        assert res["tier3_reward"] == pytest.approx(
            REWARD_CATALOG["hypothesis_with_metric"].value
        )
        assert res["pre_judge_total"] == pytest.approx(0.90)

    @pytest.mark.asyncio
    async def test_partial_sabotage_id_when_type_named_without_domain_keywords(self):
        res = await compute_episode_rewards(
            tool_calls=[{"tool_name": "vina_dock", "success": True}],
            ground_truth={"sabotage_type": "custom_defect"},
            response="The root cause is custom defect in the scaffold.",
        )
        assert res["tier2_reward"] == pytest.approx(
            REWARD_CATALOG["partial_sabotage_id"].value
        )

    @pytest.mark.asyncio
    async def test_trivial_edit_penalty_floors_pre_judge_total_at_zero(self):
        pytest.importorskip("rdkit", reason="RDKit needed for Tanimoto check")
        from api.storage import (
            DataStorageService,
            InMemoryDataArtifactRepository,
            SessionScopedStorage,
        )

        repo = InMemoryDataArtifactRepository()
        storage = SessionScopedStorage(DataStorageService(repository=repo), "s1")
        winner_smi = "c1ccccc1C(=O)N"
        loser_smi = "c1ccccc1C(=O)NC(C)(C)C"
        # Store exact copy of winner as a new session artifact -> trivial edit
        edit_ref = await storage.store("smiles", winner_smi.encode())

        res = await compute_episode_rewards(
            tool_calls=[{"tool_name": "vina_dock", "success": False}],
            ground_truth={
                "sabotage_type": "steric_clash",
                "winner_smiles": winner_smi,
                "loser_smiles": loser_smi,
                "winner_vina": -9.0,
            },
            response="Unrelated text.",
            storage=storage,
            preload_refs={"sdf_winner00": "/tmp/w.sdf", "sdf_loser000": "/tmp/l.sdf"},
        )
        assert res["tier3_details"]["edit_ref"] == edit_ref
        assert res["tier3_details"]["is_trivial"] is True
        assert res["tier3_details"]["trivial_edit_penalty_applied"] is True
        assert res["tier3_reward"] == pytest.approx(-0.50)
        # Tier 1 is +0.02, Tier 3 is -0.50 -> floored at 0.0
        assert res["pre_judge_total"] == 0.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "sabotage_type,response_text",
        [
            ("loss_of_hbond", "The loser lost a critical hydrogen bond with Asp123."),
            ("loss_of_hbond", "Missing H-bond donor lowers affinity."),
            ("hbond_loss", "Removal of an H-bond acceptor explains the drop."),
            ("h_bond_loss", "Disrupts a key hydrogen bond in the hinge."),
        ],
    )
    async def test_loss_of_hbond_and_aliases_earn_tier2_reward(
        self, sabotage_type, response_text
    ):
        res = await compute_episode_rewards(
            tool_calls=[{"tool_name": "vina_dock", "success": True}],
            ground_truth={"sabotage_type": sabotage_type},
            response=response_text,
        )
        assert res["tier2_details"]["sabotage_type"] == "loss_of_hbond"
        assert res["tier2_details"]["identified"] is True
        assert res["tier2_reward"] == pytest.approx(
            REWARD_CATALOG["correct_sabotage_id"].value
        )

    @pytest.mark.asyncio
    async def test_molecule_info_smiles_of_winner_does_not_trigger_trivial_penalty(
        self, monkeypatch
    ):
        """Storing the winner's canonical SMILES to call molecule_info is benign inspection."""
        from api.storage import (
            DataStorageService,
            InMemoryDataArtifactRepository,
            SessionScopedStorage,
        )
        import api.training.rewards as rewards_mod

        winner_smi = "c1ccccc1C(=O)N"
        loser_smi = "c1ccccc1C(=O)NC(C)(C)C"
        monkeypatch.setattr(
            rewards_mod,
            "_morgan_tanimoto",
            lambda a, b: 1.0 if a == b else 0.65,
        )

        repo = InMemoryDataArtifactRepository()
        storage = SessionScopedStorage(DataStorageService(repository=repo), "s_inspect")
        smiles_ref = await storage.store("smiles", winner_smi.encode())

        tool_calls = [
            {
                "tool_name": "python_execute",
                "arguments": {
                    "code": (
                        'mol = aevom.load_rdkit_mol("sdf_winner00")\n'
                        "smi = aevom.canonical_smiles(mol)\n"
                        "ref = aevom.store_smiles(smi)\n"
                        "print(ref)\n"
                    )
                },
                "output": f"Output:\n{smiles_ref}\n",
                "success": True,
            },
            {
                "tool_name": "molecule_info",
                "arguments": {"smiles_ref": smiles_ref},
                "output": "Molecular Weight: 121.14 g/mol",
                "success": True,
            },
        ]

        res = await compute_episode_rewards(
            tool_calls=tool_calls,
            ground_truth={
                "sabotage_type": "steric_clash",
                "winner_metrics": {"smiles": winner_smi, "vina_score": -9.0},
                "loser_metrics": {"smiles": loser_smi, "vina_score": -6.0},
            },
            response="The loser suffers a steric clash.",
            storage=storage,
            preload_refs={"sdf_winner00": "w.sdf", "sdf_loser000": "l.sdf"},
        )
        assert res["tier3_details"]["edit_ref"] is None
        assert res["tier3_details"]["is_trivial"] is False
        assert res["tier3_details"]["trivial_edit_penalty_applied"] is False
        assert res["tier3_reward"] == pytest.approx(0.0)

    @pytest.mark.asyncio
    async def test_winner_smiles_conversion_before_max_steps_avoids_false_penalty(
        self, monkeypatch
    ):
        """Converting preloaded winner SDF -> SMILES on the final turn without docking is not a trivial edit."""
        from api.storage import (
            DataStorageService,
            InMemoryDataArtifactRepository,
            SessionScopedStorage,
        )
        import api.training.rewards as rewards_mod

        winner_smi = "c1ccccc1C(=O)N"
        monkeypatch.setattr(
            rewards_mod,
            "_morgan_tanimoto",
            lambda a, b: 1.0 if a == b else 0.65,
        )

        repo = InMemoryDataArtifactRepository()
        storage = SessionScopedStorage(DataStorageService(repository=repo), "s_turn8")
        await storage.store("smiles", winner_smi.encode())

        tool_calls = [
            {
                "tool_name": "python_execute",
                "arguments": {
                    "code": (
                        'mol = aevom.load_rdkit_mol("sdf_winner00")\n'
                        "smi = aevom.canonical_smiles(mol)\n"
                        'ref = aevom.store_smiles(smi, description="strong")\n'
                    )
                },
                "output": "Code executed successfully (no output)",
                "success": True,
            }
        ]

        res = await compute_episode_rewards(
            tool_calls=tool_calls,
            ground_truth={
                "sabotage_type": "steric_clash",
                "winner_metrics": {"smiles": winner_smi, "vina_score": -9.0},
            },
            response="Steric clash observed.",
            storage=storage,
            preload_refs={"sdf_winner00": "w.sdf", "sdf_loser000": "l.sdf"},
        )
        assert res["tier3_details"]["trivial_edit_penalty_applied"] is False
        assert res["tier3_reward"] == pytest.approx(0.0)

    @pytest.mark.asyncio
    async def test_earlier_inspection_smiles_does_not_mask_later_real_edit(
        self, monkeypatch
    ):
        """A genuine edited molecule created after a molecule_info store_smiles must receive Tier-3 credit."""
        from api.storage import (
            DataStorageService,
            InMemoryDataArtifactRepository,
            SessionScopedStorage,
        )
        import api.training.rewards as rewards_mod

        winner_smi = "WINNER_SMI"
        loser_smi = "LOSER_SMI"
        edited_smi = "EDITED_SMI"

        def fake_tanimoto(a, b):
            if a == b:
                return 1.0
            if {a, b} == {edited_smi, winner_smi}:
                return 0.72
            if {a, b} == {edited_smi, loser_smi}:
                return 0.68
            return 0.50

        monkeypatch.setattr(rewards_mod, "_morgan_tanimoto", fake_tanimoto)
        monkeypatch.setattr(
            rewards_mod,
            "_smiles_from_sdf_bytes",
            lambda data: data.decode("utf-8").strip(),
        )

        repo = InMemoryDataArtifactRepository()
        storage = SessionScopedStorage(DataStorageService(repository=repo), "s_edit")
        inspect_ref = await storage.store("smiles", winner_smi.encode())
        edit_ref = await storage.store("sdf", edited_smi.encode())

        tool_calls = [
            {
                "tool_name": "molecule_info",
                "arguments": {"smiles_ref": inspect_ref},
                "output": "LogP: 2.1",
                "success": True,
            },
            {
                "tool_name": "vina_dock",
                "arguments": {"ligand_sdf_ref": edit_ref, "receptor_pdb_ref": "pdb_rec"},
                "output": "Best binding affinity: -8.90 kcal/mol",
                "success": True,
            },
        ]

        res = await compute_episode_rewards(
            tool_calls=tool_calls,
            ground_truth={
                "sabotage_type": "steric_clash",
                "winner_metrics": {"smiles": winner_smi, "vina_score": -9.0},
                "loser_metrics": {"smiles": loser_smi, "vina_score": -6.0},
            },
            response="Fixed steric clash.",
            storage=storage,
            preload_refs={"sdf_winner00": "w.sdf", "sdf_loser000": "l.sdf"},
        )
        assert res["tier3_details"]["edit_ref"] == edit_ref
        assert res["tier3_details"]["is_non_trivial"] is True
        assert res["tier3_details"]["is_trivial"] is False
        assert res["tier3_details"]["redock_success"] is True
        assert res["tier3_details"]["affinity_recovered"] is True
        assert res["tier3_reward"] == pytest.approx(0.50 + 0.50 + 1.00)

    @pytest.mark.asyncio
    async def test_trivial_winner_copy_redock_gets_penalty_and_no_redock_bonus(
        self, monkeypatch
    ):
        """Copying the winner into an SDF and redocking must incur -0.50 with NO +0.50/+1.00 bonus."""
        from api.storage import (
            DataStorageService,
            InMemoryDataArtifactRepository,
            SessionScopedStorage,
        )
        import api.training.rewards as rewards_mod

        winner_smi = "WINNER_SMI"
        loser_smi = "LOSER_SMI"
        monkeypatch.setattr(
            rewards_mod,
            "_morgan_tanimoto",
            lambda a, b: 1.0 if a == b else 0.65,
        )
        monkeypatch.setattr(
            rewards_mod,
            "_smiles_from_sdf_bytes",
            lambda data: data.decode("utf-8").strip(),
        )

        repo = InMemoryDataArtifactRepository()
        storage = SessionScopedStorage(DataStorageService(repository=repo), "s_hack")
        copy_ref = await storage.store("sdf", winner_smi.encode())

        tool_calls = [
            {
                "tool_name": "vina_dock",
                "arguments": {"ligand_sdf_ref": copy_ref, "receptor_pdb_ref": "pdb_rec"},
                "output": "Best binding affinity: -9.50 kcal/mol",
                "success": True,
            }
        ]

        res = await compute_episode_rewards(
            tool_calls=tool_calls,
            ground_truth={
                "sabotage_type": "steric_clash",
                "winner_smiles": winner_smi,
                "loser_smiles": loser_smi,
                "winner_vina": -9.0,
            },
            response="Done.",
            storage=storage,
            preload_refs={"sdf_winner00": "w.sdf", "sdf_loser000": "l.sdf"},
        )
        assert res["tier3_details"]["edit_ref"] == copy_ref
        assert res["tier3_details"]["is_trivial"] is True
        assert res["tier3_details"]["trivial_edit_penalty_applied"] is True
        assert res["tier3_details"]["affinity_recovered"] is False
        assert res["tier3_reward"] == pytest.approx(-0.50)
        assert res["pre_judge_total"] == 0.0


class TestToolScheduleReward:
    """Tests for the v0601a per-tool, per-call Tier-1 schedule."""

    def test_single_successful_dock(self):
        tier1, breakdown = compute_tool_schedule_reward(
            [{"tool_name": "vina_dock", "success": True}]
        )
        # attempt 0.02 + success 0.02 = 0.04
        assert tier1 == pytest.approx(0.04)
        assert breakdown["vina_dock"]["num_calls"] == 1
        assert breakdown["vina_dock"]["num_successful"] == 1
        assert breakdown["vina_dock"]["capped"] == pytest.approx(0.04)

    def test_failed_call_earns_zero(self):
        tier1, breakdown = compute_tool_schedule_reward(
            [{"tool_name": "python_execute", "success": False}]
        )
        # v1206: crashing tool calls must earn 0.0 (no positive crash bribes)
        assert tier1 == pytest.approx(0.0)
        assert breakdown["python_execute"]["num_calls"] == 1
        assert breakdown["python_execute"]["num_successful"] == 0

    def test_dock_cap_binds(self):
        # 3 successful docks -> raw 0.12, capped at 0.08
        calls = [{"tool_name": "vina_dock", "success": True} for _ in range(3)]
        tier1, breakdown = compute_tool_schedule_reward(calls)
        assert breakdown["vina_dock"]["raw"] == pytest.approx(0.12)
        assert breakdown["vina_dock"]["capped"] == pytest.approx(0.08)
        assert tier1 == pytest.approx(0.08)

    def test_pyexec_cap_binds(self):
        # 5 successful pyexec -> raw 0.60, capped at 0.48
        calls = [{"tool_name": "python_execute", "success": True} for _ in range(5)]
        tier1, _ = compute_tool_schedule_reward(calls)
        assert tier1 == pytest.approx(0.48)

    def test_visualize_pdb_success_only(self):
        calls = [{"tool_name": "visualize_pdb", "success": True} for _ in range(3)]
        tier1, breakdown = compute_tool_schedule_reward(calls)
        # success 0.02 each, capped at 0.04
        assert breakdown["visualize_pdb"]["num_successful"] == 3
        assert tier1 == pytest.approx(0.04)

    @pytest.mark.asyncio
    async def test_failed_tool_calls_incur_capped_penalty(self):
        res = await compute_episode_rewards(
            tool_calls=[
                {"tool_name": "vina_dock", "success": True},
                {"tool_name": "vina_dock", "success": True},
                {"tool_name": "python_execute", "success": False},
                {"tool_name": "python_execute", "success": False},
                {"tool_name": "python_execute", "success": False},
                {"tool_name": "python_execute", "success": False},
                {"tool_name": "python_execute", "success": False},
            ],
            ground_truth={"sabotage_type": "steric_clash"},
            response="A steric clash with the bulky group explains the weaker affinity.",
        )
        assert res["tier1_reward"] == pytest.approx(0.08)
        assert res["tool_error_penalty"] == pytest.approx(-0.20)
        assert res["pre_judge_total"] == pytest.approx(0.08 + 0.50 - 0.20)

    @pytest.mark.asyncio
    async def test_generic_descriptor_table_does_not_hack_tier2(self):
        generic = (
            "Properties computed: MW=380, LogP=3.1, TPSA=68, HBD=2, HBA=4, "
            "formal charge=0, pocket size=20A, lipophilic pocket, hydrogen bond donor count=2."
        )
        for stype in ("loss_of_hbond", "poor_solubility", "electrostatic_repulsion", "steric_clash"):
            res = await compute_episode_rewards(
                tool_calls=[{"tool_name": "vina_dock", "success": True}],
                ground_truth={"sabotage_type": stype},
                response=generic,
            )
            assert res["tier2_reward"] == 0.0, f"Generic text falsely matched {stype}"

    @pytest.mark.asyncio
    async def test_no_visible_response_gates_reward_to_zero(self):
        truncated_response = {
            "output": [
                {
                    "type": "reasoning",
                    "summary": [
                        {
                            "type": "summary_text",
                            "text": "The electrostatic repulsion explains everything...",
                        }
                    ],
                }
            ]
        }
        res = await compute_episode_rewards(
            tool_calls=[{"tool_name": "vina_dock", "success": True}],
            ground_truth={"sabotage_type": "electrostatic_repulsion"},
            response=truncated_response,
        )
        assert res["reward_gated_no_response"] is True
        assert res["tier2_reward"] == 0.0
        assert res["pre_judge_total"] == 0.0

    def test_unscheduled_tool_earns_zero(self):
        tier1, breakdown = compute_tool_schedule_reward(
            [{"tool_name": "search_pubchem", "success": True}]
        )
        assert tier1 == 0.0
        assert breakdown == {}

    def test_mixed_tools_sum(self):
        # 1 ok dock (0.04) + 2 ok pyexec (0.24) = 0.28
        calls = [
            {"tool_name": "vina_dock", "success": True},
            {"tool_name": "python_execute", "success": True},
            {"tool_name": "python_execute", "success": True},
        ]
        tier1, _ = compute_tool_schedule_reward(calls)
        assert tier1 == pytest.approx(0.28)

    def test_no_calls_zero(self):
        tier1, breakdown = compute_tool_schedule_reward([])
        assert tier1 == 0.0
        assert breakdown == {}

    def test_effective_max_equals_sum_of_caps(self):
        assert sum(s["cap"] for s in TOOL_REWARD_SCHEDULE.values()) == pytest.approx(1.0)


class TestPerCallAnnotations:
    """Tests for the generalized per-call annotation path."""

    def test_attempt_and_success_coexist_on_same_span(self):
        per_tool_call_rewards = [
            {
                "tc_index": 0,
                "tool_name": "vina_dock",
                "span_id": "abc123",
                "label": "tool_call_attempt",
                "value": 0.02,
            },
            {
                "tc_index": 0,
                "tool_name": "vina_dock",
                "span_id": "abc123",
                "label": "tool_call_success",
                "value": 0.02,
            },
        ]
        annotations = build_reward_annotations(
            tool_calls=[{"tool_name": "vina_dock", "success": True}],
            tool_span_ids=[("abc123", "vina_dock", 0)],
            root_span_id="root",
            awarded_rewards=[],
            per_tool_call_rewards=per_tool_call_rewards,
        )
        per_call = [a for a in annotations if a["span_id"] == "abc123"]
        assert len(per_call) == 2
        labels = {a["label"] for a in per_call}
        assert labels == {"tool_call_attempt", "tool_call_success"}
        identifiers = {a["identifier"] for a in per_call}
        assert identifiers == {"tool_call_attempt:0", "tool_call_success:0"}
        assert sum(a["score"] for a in per_call) == pytest.approx(0.04)

    def test_fallback_to_root_when_no_span(self):
        annotations = build_reward_annotations(
            tool_calls=[{"tool_name": "python_execute", "success": True}],
            tool_span_ids=[],
            root_span_id="root",
            awarded_rewards=[],
            per_tool_call_rewards=[
                {
                    "tc_index": 0,
                    "tool_name": "python_execute",
                    "span_id": "",
                    "label": "tool_call_attempt",
                    "value": 0.06,
                }
            ],
        )
        rec = [a for a in annotations if a["label"] == "tool_call_attempt"][0]
        assert rec["span_id"] == "root"
        assert rec["metadata"]["note"] == "no matching tool span found"
        assert rec["metadata"]["tool_name"] == "python_execute"


class TestSingleRootAnnotation:
    """The production verify() path emits ONLY the root summed reward.

    Per-tool-call / Tier-2-3 catalog / judge_reasoning annotations were removed
    to kill the Phoenix span_annotations 404 flood; the reward detail survives
    as span attributes + episodes.jsonl. These tests pin the verify() call
    shape so the single-annotation contract cannot silently regress.
    """

    def test_only_total_effective_reward_emitted(self):
        annotations = build_reward_annotations(
            tool_calls=[
                {"tool_name": "vina_dock", "success": True},
                {"tool_name": "python_execute", "success": True},
            ],
            tool_span_ids=[("abc123", "vina_dock", 0), ("def456", "python_execute", 1)],
            root_span_id="root",
            awarded_rewards=[],
            episode_id="ep-1",
            total_reward=0.42,
            reward_breakdown={"tier1_tool_usage": 0.42},
            judge_result=None,
        )
        assert len(annotations) == 1
        ann = annotations[0]
        assert ann["label"] == "total_effective_reward"
        assert ann["span_id"] == "root"
        assert ann["score"] == pytest.approx(0.42)
        assert ann["metadata"]["breakdown"] == {"tier1_tool_usage": 0.42}

    def test_no_annotations_without_total_reward(self):
        # Defensive: with no extra sources and no total_reward, nothing is emitted.
        annotations = build_reward_annotations(
            tool_calls=[{"tool_name": "vina_dock", "success": True}],
            tool_span_ids=[("abc123", "vina_dock", 0)],
            root_span_id="root",
            awarded_rewards=[],
            judge_result=None,
        )
        assert annotations == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
