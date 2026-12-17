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

"""Family 4 RLVR verifier: 3D Structure Selection, Geometry & Density Analysis.

Aligned with SMDD-Bench and Harbor structural tasks:
  - Exact residue-set F1 on conserved H-bonds / salt bridges / pi-stacking
  - Numerical tolerance checks on measured distances (Angstroms), angles, RSCC
  - Exact categorical flags (e.g., density_flag: "pass" | "warning" | "fail")
  - Bioisostere / fragment ranking Spearman rho
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from api.training.verifiers import (
    TaskVerifier,
    VerifierResult,
    compute_tool_error_penalty,
    extract_json_payload,
    register_verifier,
    set_f1,
)
from api.training.verifiers.paralog_selectivity import _compute_spearman


@register_verifier
class StructureQAVerifier(TaskVerifier):
    """Family 4: 3D Structure Selection, Geometry, PLIP & Density QA."""

    family = "structure_qa"

    async def verify(
        self,
        *,
        tool_calls: List[Dict[str, Any]],
        ground_truth: Dict[str, Any],
        response: str,
        storage: Any = None,
        preload_refs: Optional[Dict[str, str]] = None,
        rewards_config: Optional[Dict[str, Any]] = None,
        session: Any = None,
    ) -> VerifierResult:
        tool_names = [tc.get("tool_name", tc.get("name", "")) for tc in (tool_calls or [])]
        if not response or not response.strip():
            return VerifierResult(
                task_family=self.family,
                total_reward=0.0,
                passed=False,
                reward_gated_no_response=True,
                details={"tool_names_used": tool_names},
            )
        if not tool_calls:
            return VerifierResult(
                task_family=self.family,
                total_reward=0.0,
                passed=False,
                reward_gated_no_tools=True,
                details={"tool_names_used": []},
            )

        payload = extract_json_payload(response) or {}
        err_penalty, num_errors = compute_tool_error_penalty(tool_calls)

        sub_scores: List[float] = []
        components: Dict[str, float] = {}
        details: Dict[str, Any] = {
            "tool_names_used": sorted(set(tool_names)),
            "num_tool_errors": num_errors,
            "parsed_json": bool(payload),
        }

        # 1. Exact residue sets (e.g., hbond_residues, pi_stack_residues)
        gt_sets: Dict[str, List[str]] = ground_truth.get("expected_sets") or {}
        for key, truth_items in gt_sets.items():
            pred_items = payload.get(key) or []
            f1 = set_f1(set(pred_items), set(truth_items))
            components[f"set_{key}_f1"] = round(f1, 4)
            sub_scores.append(f1)

        # 2. Numerical measurements within tolerance
        # Format: {"pi_distance_A": {"value": 3.72, "tol": 0.15}, ...}
        gt_nums: Dict[str, Any] = ground_truth.get("expected_numbers") or {}
        for key, spec in gt_nums.items():
            target = float(spec["value"]) if isinstance(spec, dict) else float(spec)
            tol = float(spec.get("tol", 0.15)) if isinstance(spec, dict) else 0.15
            hit = 0.0
            if key in payload:
                try:
                    val = float(payload[key])
                    if abs(val - target) <= tol:
                        hit = 1.0
                except (TypeError, ValueError):
                    hit = 0.0
            components[f"num_{key}"] = hit
            sub_scores.append(hit)

        # 3. Exact enum / flag fields (e.g., density_flag, best_pdb_id)
        gt_exact: Dict[str, Any] = ground_truth.get("expected_exact") or {}
        for key, target in gt_exact.items():
            pred = payload.get(key)
            hit = (
                1.0
                if pred is not None
                and str(pred).strip().lower() == str(target).strip().lower()
                else 0.0
            )
            components[f"exact_{key}"] = hit
            sub_scores.append(hit)

        # 4. Ranking Spearman rho (e.g., ESP-Sim bioisostere ranking)
        gt_rank: Dict[str, float] = ground_truth.get("expected_ranking") or {}
        if gt_rank:
            pred_rank = payload.get("ranking_scores") or {}
            common = [k for k in gt_rank if k in pred_rank]
            rho = None
            if len(common) >= 3:
                try:
                    rho = _compute_spearman(
                        [float(gt_rank[k]) for k in common],
                        [float(pred_rank[k]) for k in common],
                    )
                except (TypeError, ValueError):
                    rho = None
            details["ranking_spearman"] = round(rho, 4) if rho is not None else None
            score = max(0.0, rho or 0.0)
            components["ranking_spearman"] = round(score, 4)
            sub_scores.append(score)

        mean_score = (sum(sub_scores) / len(sub_scores)) if sub_scores else 0.0
        total = round(max(0.0, mean_score + err_penalty), 4)
        pass_threshold = float(ground_truth.get("pass_threshold", 0.80))
        passed = bool(payload and total >= pass_threshold and num_errors == 0)

        return VerifierResult(
            task_family=self.family,
            total_reward=total,
            passed=passed,
            components=components,
            details=details,
            tool_error_penalty=err_penalty,
            skip_judge=True,
        )
