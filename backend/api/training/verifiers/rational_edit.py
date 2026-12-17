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

"""Family 1 RLVR verifier: Rational Diagnosis & Constrained Molecular Editing.

Extends `compute_episode_rewards` with verifiable medicinal-chemistry quality
gates (Ether0 / MolReAct style):
  - RDKit valence/sanitization check on edited SMILES
  - QED floor (default >= 0.40) and synthetic accessibility ceiling (SA <= 4.5)
  - Zero PAINS structural alerts (when RDKit FilterCatalog is installed)
  - Optional PoseBusters validity check when `pose_validate` ran on the edit
  - Strict structured-enum `sabotage_type` verification bonus (no substring hack)
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from api.training.rewards import compute_episode_rewards
from api.training.verifiers import (
    TaskVerifier,
    VerifierResult,
    extract_json_payload,
    register_verifier,
)


def _evaluate_medchem_gates(
    smiles: Optional[str],
    *,
    min_qed: float = 0.40,
    max_sa: float = 4.5,
    require_no_pains: bool = True,
) -> Dict[str, Any]:
    """Run deterministic RDKit drug-likeness / PAINS / SA gates on a SMILES."""
    result: Dict[str, Any] = {
        "smiles": smiles,
        "rdkit_available": False,
        "valid_smiles": False,
        "qed": None,
        "sa_score": None,
        "pains_alerts": None,
        "passed": False,
        "reasons": [],
    }
    if not smiles or not isinstance(smiles, str):
        result["reasons"].append("missing_smiles")
        return result

    try:
        from rdkit import Chem
        from rdkit.Chem import FilterCatalog, QED
    except ImportError:
        result["reasons"].append("rdkit_unavailable")
        return result

    result["rdkit_available"] = True
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        result["reasons"].append("invalid_smiles")
        return result
    result["valid_smiles"] = True

    qed_val = float(QED.qed(mol))
    result["qed"] = round(qed_val, 4)
    if qed_val < min_qed:
        result["reasons"].append(f"qed_below_{min_qed:.2f}({qed_val:.2f})")

    if require_no_pains:
        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
        catalog = FilterCatalog.FilterCatalog(params)
        matches = list(catalog.GetMatches(mol))
        result["pains_alerts"] = len(matches)
        if matches:
            result["reasons"].append(f"pains_alerts({len(matches)})")

    # SA score via RDKit Contrib sascorer when available
    try:
        import os
        import sys
        from rdkit.Chem import RDConfig

        sa_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
        if sa_dir not in sys.path:
            sys.path.insert(0, sa_dir)
        import sascorer  # type: ignore

        sa_val = float(sascorer.calculateScore(mol))
        result["sa_score"] = round(sa_val, 3)
        if sa_val > max_sa:
            result["reasons"].append(f"sa_above_{max_sa:.1f}({sa_val:.2f})")
    except Exception:
        pass

    result["passed"] = len(result["reasons"]) == 0
    return result


def _check_posebusters_tool_output(tool_calls: List[Dict[str, Any]]) -> Optional[bool]:
    """Inspect `pose_validate` tool outputs if the agent validated its pose."""
    saw_check = False
    for tc in reversed(tool_calls or []):
        name = tc.get("tool_name") or tc.get("name") or ""
        if name != "pose_validate" or not tc.get("success", True):
            continue
        saw_check = True
        out = str(tc.get("output") or "")
        try:
            data = json.loads(out)
            if isinstance(data, dict):
                if data.get("all_passed") is True or data.get("passed") is True:
                    return True
                if data.get("all_passed") is False or data.get("passed") is False:
                    return False
        except json.JSONDecodeError:
            pass
        if re.search(r"\b(?:all[_ ]checks[_ ]passed|posebusters\s*:\s*pass)\b", out, re.I):
            return True
        if re.search(r"\b(?:posebusters\s*:\s*fail|failed\s+\d+\s+checks)\b", out, re.I):
            return False
    return None if not saw_check else False


@register_verifier
class RationalEditVerifier(TaskVerifier):
    """Family 1: Diagnosis + Constrained Molecular Editing + MedChem Gates."""

    family = "rational_edit"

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
        base = await compute_episode_rewards(
            tool_calls=tool_calls,
            ground_truth=ground_truth,
            response=response,
            storage=storage,
            preload_refs=preload_refs,
            rewards_config=rewards_config,
        )

        if base.get("reward_gated_no_response") or base.get("reward_gated_no_tools"):
            return VerifierResult(
                task_family=self.family,
                total_reward=0.0,
                passed=False,
                components={"base_reward": 0.0, "medchem_bonus": 0.0},
                details={"base": base},
                tool_error_penalty=float(base.get("tool_error_penalty", 0.0)),
                reward_gated_no_response=bool(base.get("reward_gated_no_response")),
                reward_gated_no_tools=bool(base.get("reward_gated_no_tools")),
                skip_judge=True,
            )

        tier3 = base.get("tier3_details", {})
        payload = extract_json_payload(response) or {}
        edit_smiles = tier3.get("edit_smiles") or payload.get("edited_smiles")

        min_qed = float(ground_truth.get("min_qed", 0.40))
        max_sa = float(ground_truth.get("max_sa", 4.5))
        gate = _evaluate_medchem_gates(edit_smiles, min_qed=min_qed, max_sa=max_sa)
        pb_passed = _check_posebusters_tool_output(tool_calls)

        # Structured-enum diagnosis check (strict equality against ground truth)
        expected_sabotage = str(ground_truth.get("sabotage_type", "")).strip().lower()
        pred_sabotage = str(payload.get("sabotage_type", "")).strip().lower()
        enum_match = bool(expected_sabotage and pred_sabotage == expected_sabotage)

        medchem_bonus = 0.0
        if gate["valid_smiles"]:
            if gate["passed"]:
                medchem_bonus += 0.25
            else:
                medchem_bonus -= 0.25
        if pb_passed is True:
            medchem_bonus += 0.15
        elif pb_passed is False:
            medchem_bonus -= 0.15
        if enum_match:
            medchem_bonus += 0.10

        total = round(max(0.0, float(base["pre_judge_total"]) + medchem_bonus), 4)
        passed = bool(
            tier3.get("is_non_trivial")
            and tier3.get("affinity_recovered")
            and (not gate["rdkit_available"] or gate["passed"])
            and pb_passed is not False
        )

        return VerifierResult(
            task_family=self.family,
            total_reward=total,
            passed=passed,
            components={
                "tier1_reward": float(base["tier1_reward"]),
                "tier2_reward": float(base["tier2_reward"]),
                "tier3_reward": float(base["tier3_reward"]),
                "medchem_bonus": round(medchem_bonus, 4),
            },
            details={
                "tool_names_used": base.get("tool_names_used", []),
                "medchem_gate": gate,
                "posebusters_passed": pb_passed,
                "structured_enum_match": enum_match,
                "tier3_details": tier3,
            },
            tool_error_penalty=float(base.get("tool_error_penalty", 0.0)),
            skip_judge=bool(ground_truth.get("pure_rlvr", False)),
        )
