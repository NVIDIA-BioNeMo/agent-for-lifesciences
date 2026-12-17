# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for P3 RLVR verifiers, Stage-0 distillation, and checkpoint gates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPTS_DIR = REPO_ROOT / "training" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from api.training.verifiers import (  # noqa: E402
    list_verifiers,
    verify_episode_by_family,
)
import distill_gold_trajectories as distill_mod  # noqa: E402
import eval_checkpoint_gate as gate_mod  # noqa: E402


def test_all_five_rlvr_verifiers_registered():
    families = list_verifiers()
    assert families == [
        "lcm_memory",
        "paralog_selectivity",
        "rational_edit",
        "sar_informatics",
        "structure_qa",
    ]


@pytest.mark.asyncio
async def test_paralog_selectivity_verifier_passes_and_rejects_inverted_ranking():
    gt = {
        "task_family": "paralog_selectivity",
        "non_conserved_residues": ["ALA240", "GLY312", "VAL341"],
        "conserved_waters": ["HOH501", "HOH514"],
        "selective_labels": {"c1": 1, "c2": 1, "c3": 0, "c4": 0},
        "selectivity_ratios": {"c1": 2.1, "c2": 1.6, "c3": -0.2, "c4": -1.1},
        "matched_pairs": [["c1", "c3"], ["c2", "c4"]],
    }
    good_resp = """Analysis complete:
```json
{
  "non_conserved_residues": ["ALA240", "GLY312", "VAL341"],
  "conserved_waters": ["HOH501", "HOH514"],
  "selectivity_scores": {"c1": 2.0, "c2": 1.4, "c3": -0.5, "c4": -1.0}
}
```
"""
    tool_calls = [
        {"tool_name": "compare_paralog_pockets", "success": True},
        {"tool_name": "crystal_waters", "success": True},
        {"tool_name": "vina_dock", "success": True},
    ]
    res = await verify_episode_by_family(
        task_family="paralog_selectivity",
        tool_calls=tool_calls,
        ground_truth=gt,
        response=good_resp,
    )
    assert res.passed is True
    assert res.total_reward == pytest.approx(1.0, abs=1e-4)
    assert res.details["roc_auc"] == 1.0
    assert res.details["matched_pair_sign_acc"] == 1.0

    # Inverted ranking + empty visible response must fail
    bad_resp = '```json\n{"non_conserved_residues": ["ALA240"], "selectivity_scores": {"c1": -2.0, "c2": -1.0, "c3": 1.0, "c4": 2.0}}\n```'
    res_bad = await verify_episode_by_family(
        task_family="paralog_selectivity",
        tool_calls=tool_calls,
        ground_truth=gt,
        response=bad_resp,
    )
    assert res_bad.passed is False
    assert res_bad.details["roc_auc"] == 0.0

    res_empty = await verify_episode_by_family(
        task_family="paralog_selectivity",
        tool_calls=tool_calls,
        ground_truth=gt,
        response="   ",
    )
    assert res_empty.passed is False
    assert res_empty.total_reward == 0.0
    assert res_empty.reward_gated_no_response is True


@pytest.mark.asyncio
async def test_sar_informatics_verifier_checks_enrichment_mpo_and_metrics():
    gt = {
        "task_family": "sar_informatics",
        "true_actives": ["CMPD_01", "CMPD_02", "CMPD_03"],
        "top_k": 2,
        "mpo_constraints": {
            "max_mw": 450,
            "max_logp": 4.0,
            "max_tpsa": 120,
            "min_qed": 0.4,
            "forbidden_smarts": ["[N+](=O)[O-]"],
        },
        "expected_metrics": {"scaffold_cv_auc": 0.84},
        "metric_tolerance": 0.03,
    }
    good_resp = """```json
{
  "selected_ids": ["CMPD_01", "CMPD_02"],
  "selected_smiles": ["CC(=O)Nc1ccc(O)cc1", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"],
  "metrics": {"scaffold_cv_auc": 0.85}
}
```"""
    tools = [
        {"tool_name": "train_sar_model", "success": True},
        {"tool_name": "molecule_gates", "success": True},
    ]
    res = await verify_episode_by_family(
        task_family="sar_informatics",
        tool_calls=tools,
        ground_truth=gt,
        response=good_resp,
    )
    assert res.passed is True
    assert res.total_reward == pytest.approx(1.0, abs=1e-4)

    # Nitro aromatic fails forbidden SMARTS constraint
    bad_resp = """```json
{
  "selected_ids": ["CMPD_99", "CMPD_98"],
  "selected_smiles": ["O=[N+]([O-])c1ccccc1"],
  "metrics": {"scaffold_cv_auc": 0.50}
}
```"""
    res_bad = await verify_episode_by_family(
        task_family="sar_informatics",
        tool_calls=tools,
        ground_truth=gt,
        response=bad_resp,
    )
    assert res_bad.passed is False
    assert res_bad.total_reward < 0.25


@pytest.mark.asyncio
async def test_structure_qa_verifier_numerical_and_set_grading():
    gt = {
        "task_family": "structure_qa",
        "expected_sets": {"hbond_residues": ["ASP189", "SER195"]},
        "expected_numbers": {"pi_distance_A": {"value": 3.70, "tol": 0.15}},
        "expected_exact": {"density_flag": "pass"},
        "expected_ranking": {"iso_1": 0.91, "iso_2": 0.72, "iso_3": 0.44},
    }
    resp = """```json
{
  "hbond_residues": ["ASP189", "SER195"],
  "pi_distance_A": 3.74,
  "density_flag": "pass",
  "ranking_scores": {"iso_1": 0.90, "iso_2": 0.75, "iso_3": 0.40}
}
```"""
    res = await verify_episode_by_family(
        task_family="structure_qa",
        tool_calls=[
            {"tool_name": "plip_interactions", "success": True},
            {"tool_name": "validate_density", "success": True},
        ],
        ground_truth=gt,
        response=resp,
    )
    assert res.passed is True
    assert res.total_reward == pytest.approx(1.0, abs=1e-4)


@pytest.mark.asyncio
async def test_lcm_memory_verifier_requires_summary_expansion_and_no_recompute():
    gt = {
        "task_family": "lcm_memory",
        "expected_facts": {"best_ref": "sdf_edit_42", "vina_kcal": -9.4},
        "required_tools": ["search_session_history"],
        "target_summary_id": "sum_0003",
        "forbidden_recompute_tools": ["vina_dock"],
    }
    resp = '```json\n{"best_ref": "sdf_edit_42", "vina_kcal": -9.4}\n```'

    # Clean recall via summary expansion, zero redundant re-docking
    res_good = await verify_episode_by_family(
        task_family="lcm_memory",
        tool_calls=[
            {
                "tool_name": "search_session_history",
                "arguments": {"expand_id": "sum_0003"},
                "success": True,
            }
        ],
        ground_truth=gt,
        response=resp,
    )
    assert res_good.passed is True
    assert res_good.total_reward == pytest.approx(1.0, abs=1e-4)

    # Redundant vina_dock recomputation drops efficiency score and fails gate
    res_recompute = await verify_episode_by_family(
        task_family="lcm_memory",
        tool_calls=[
            {
                "tool_name": "search_session_history",
                "arguments": {"expand_id": "sum_0003"},
                "success": True,
            },
            {"tool_name": "vina_dock", "arguments": {}, "success": True},
        ],
        ground_truth=gt,
        response=resp,
    )
    assert res_recompute.passed is False
    assert res_recompute.details["redundant_tools_called"] == ["vina_dock"]


@pytest.mark.asyncio
async def test_rational_edit_verifier_rewards_clean_medchem_and_posebusters():
    gt = {
        "task_family": "rational_edit",
        "sabotage_type": "steric_clash",
        "winner_vina": -9.0,
        "loser_vina": -6.0,
        "delta_vina": -3.0,
        "pure_rlvr": True,
    }
    resp = (
        "The loser suffers from a severe steric clash in the hinge pocket.\n"
        '```json\n{"sabotage_type": "steric_clash", "edited_smiles": "CC(=O)Nc1ccc(O)cc1"}\n```'
    )
    tools = [
        {"tool_name": "vina_dock", "arguments": {"ligand_ref": "sdf_winner"}, "output": "affinity: -9.0 kcal/mol", "success": True},
        {"tool_name": "vina_dock", "arguments": {"ligand_ref": "sdf_loser"}, "output": "affinity: -6.0 kcal/mol", "success": True},
        {"tool_name": "pose_validate", "arguments": {}, "output": '{"all_passed": true}', "success": True},
    ]
    res = await verify_episode_by_family(
        task_family="rational_edit",
        tool_calls=tools,
        ground_truth=gt,
        response=resp,
    )
    assert res.details["structured_enum_match"] is True
    assert res.details["posebusters_passed"] is True
    assert res.components["medchem_bonus"] > 0
    assert res.skip_judge is True


@pytest.mark.asyncio
async def test_distill_gold_trajectories_filters_by_verifier_and_error_rate():
    records = [
        {
            "task_id": "mem_01",
            "task_family": "lcm_memory",
            "messages": [
                {"role": "system", "content": "You are Aevom."},
                {"role": "user", "content": "Recall best ref from sum_0001."},
                {"role": "assistant", "content": '```json\n{"best_ref": "sdf_7"}\n```'},
            ],
            "tool_calls": [
                {
                    "tool_name": "search_session_history",
                    "arguments": {"expand_id": "sum_0001"},
                    "success": True,
                }
            ],
            "final_response": '```json\n{"best_ref": "sdf_7"}\n```',
            "ground_truth": {
                "task_family": "lcm_memory",
                "expected_facts": {"best_ref": "sdf_7"},
                "target_summary_id": "sum_0001",
            },
        },
        {
            "task_id": "mem_02_noisy",
            "task_family": "lcm_memory",
            "messages": [
                {"role": "system", "content": "You are Aevom."},
                {"role": "user", "content": "Recall best ref."},
                {"role": "assistant", "content": '```json\n{"best_ref": "sdf_7"}\n```'},
            ],
            "tool_calls": [
                {"tool_name": "python_execute", "success": False},
                {"tool_name": "search_session_history", "arguments": {"expand_id": "sum_0001"}, "success": True},
            ],
            "final_response": '```json\n{"best_ref": "sdf_7"}\n```',
            "ground_truth": {
                "task_family": "lcm_memory",
                "expected_facts": {"best_ref": "sdf_7"},
                "target_summary_id": "sum_0001",
            },
        },
    ]
    sft_rows, mopd_rows, summary = await distill_mod.filter_and_score_trajectories(
        records, min_reward=0.80, max_tool_error_rate=0.05
    )
    assert len(sft_rows) == 1
    assert sft_rows[0]["task_id"] == "mem_01"
    assert len(mopd_rows) == 1
    assert mopd_rows[0]["ground_truth"]["task_family"] == "lcm_memory"
    assert summary["counts"]["rejected_tool_error_rate"] == 1
    assert summary["acceptance_rate"] == 0.5


def test_eval_checkpoint_gate_passes_and_fails_cleanly(tmp_path: Path):
    # Harbor job dir
    harbor_dir = tmp_path / "harbor_job"
    t1 = harbor_dir / "trial_1"
    t1.mkdir(parents=True)
    (t1 / "result.json").write_text(
        json.dumps({"verifier_result": {"rewards": {"reward": 0.90}}})
    )

    # SMDD-Bench summary
    smdd_path = tmp_path / "eval_summary.json"
    smdd_path.write_text(
        json.dumps(
            {"totals": {"tasks_evaluated": 20, "tasks_passed": 8, "tasks_errored": 1}}
        )
    )

    # Paralog summary
    paralog_path = tmp_path / "paralog_summary.json"
    paralog_path.write_text(
        json.dumps(
            {
                "rungs": [
                    {"name": "pgk", "auc": 0.82, "matched_pair_sign_acc": 0.75},
                    {"name": "cdk", "auc": 0.78, "matched_pair_sign_acc": 0.65},
                ]
            }
        )
    )

    # Held-out RLVR metrics JSONL
    rlvr_path = tmp_path / "episodes_metrics.jsonl"
    rlvr_path.write_text(
        "\n".join(
            [
                json.dumps({"total_reward": 0.85, "num_tool_calls": 4, "num_tool_errors": 0, "reward_gated_no_response": False}),
                json.dumps({"total_reward": 0.75, "num_tool_calls": 6, "num_tool_errors": 1, "reward_gated_no_response": False}),
            ]
        )
        + "\n"
    )

    report = gate_mod.run_checkpoint_gate(
        harbor_job_dir=harbor_dir,
        smdd_summary=smdd_path,
        paralog_summary=paralog_path,
        rlvr_metrics=rlvr_path,
    )
    assert report["passed"] is True
    assert len(report["suites"]) == 4

    # Raising SMDD floor above 0.40 causes overall gate failure
    fail_report = gate_mod.run_checkpoint_gate(
        harbor_job_dir=harbor_dir,
        smdd_summary=smdd_path,
        min_smdd_pass_rate=0.60,
    )
    assert fail_report["passed"] is False


def test_stage0_mopd_and_stage2_super_vl_configs_enforce_nemotron35_settings():
    mopd_cfg = yaml.safe_load(
        (REPO_ROOT / "training/configs/grpo/aevom_mopd_35_lightning_from_super_vl.yaml").read_text()
    )
    assert mopd_cfg["distillation"]["method"] == "mopd"
    assert mopd_cfg["policy"]["generation"]["vllm_cfg"]["enable_prefix_caching"] is False
    assert mopd_cfg["policy"]["generation"]["vllm_kwargs"]["mamba_ssm_cache_dtype"] == "float32"
    assert mopd_cfg["env"]["aevom"]["pyexec_sandbox_backend"] == "bwrap"

    super_cfg = yaml.safe_load(
        (REPO_ROOT / "training/configs/grpo/aevom_grpo_35_super_vl_automodel.yaml").read_text()
    )
    assert "Super-VL-120B-A12B" in super_cfg["policy"]["model_name"]
    assert super_cfg["grpo"]["adv_estimator"]["name"] == "gdpo"
    assert super_cfg["loss_fn"]["ratio_clip_max"] == 0.28
    assert super_cfg["loss_fn"]["token_level_loss"] is True
    assert super_cfg["loss_fn"]["sequence_level_importance_ratios"] is False
    assert super_cfg["policy"]["hf_config_overrides"]["num_nextn_predict_layers"] == 0
    assert super_cfg["policy"]["automodel_cfg"]["moe_parallelizer"]["ignore_router_for_ac"] is True
    assert super_cfg["policy"]["generation"]["vllm_cfg"]["enable_prefix_caching"] is False
    assert super_cfg["policy"]["generation"]["vllm_cfg"]["http_server_serving_chat_kwargs"]["tool_parser"] == "qwen3_coder"
    assert super_cfg["policy"]["generation"]["vllm_cfg"]["http_server_serving_chat_kwargs"]["reasoning_parser"] == "nemotron_v3"
