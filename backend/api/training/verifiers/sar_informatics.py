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

"""Family 3 RLVR verifier: SAR / MMP / DEL / Lead-Optimization Informatics.

Pure CPU verifiable grading (< 3s/rollout) across three sub-checks:
  1. Top-K active enrichment / shortlist precision (e.g., DEL / SAR screening).
  2. Multi-parameter optimization (MPO) constraint satisfaction across selected
     SMILES (MW, LogP, TPSA, QED, forbidden SMARTS).
  3. Reported model / MMP quantitative accuracy (scaffold-CV ROC-AUC or
     matched-molecular-pair delta within tolerance).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from api.training.verifiers import (
    TaskVerifier,
    VerifierResult,
    compute_tool_error_penalty,
    extract_json_payload,
    register_verifier,
)


def _check_mpo_constraints(
    smiles_list: List[str],
    constraints: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate RDKit MPO constraints over selected candidate SMILES."""
    if not smiles_list:
        return {"checked": 0, "passing": 0, "pass_rate": 0.0, "rdkit_available": True}
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, QED
    except ImportError:
        return {"checked": 0, "passing": 0, "pass_rate": 0.0, "rdkit_available": False}

    forbidden_mols = [
        Chem.MolFromSmarts(s)
        for s in (constraints.get("forbidden_smarts") or [])
        if Chem.MolFromSmarts(s) is not None
    ]
    passing = 0
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)
        qed = QED.qed(mol)
        ok = True
        if "max_mw" in constraints and mw > float(constraints["max_mw"]):
            ok = False
        if "max_logp" in constraints and logp > float(constraints["max_logp"]):
            ok = False
        if "min_logp" in constraints and logp < float(constraints["min_logp"]):
            ok = False
        if "max_tpsa" in constraints and tpsa > float(constraints["max_tpsa"]):
            ok = False
        if "min_qed" in constraints and qed < float(constraints["min_qed"]):
            ok = False
        if any(mol.HasSubstructMatch(pat) for pat in forbidden_mols):
            ok = False
        if ok:
            passing += 1
    return {
        "checked": len(smiles_list),
        "passing": passing,
        "pass_rate": round(passing / len(smiles_list), 4),
        "rdkit_available": True,
    }


@register_verifier
class SARInformaticsVerifier(TaskVerifier):
    """Family 3: SAR / MMP / DEL / MPO Informatics."""

    family = "sar_informatics"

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
        components: Dict[str, float] = {}
        details: Dict[str, Any] = {
            "tool_names_used": sorted(set(tool_names)),
            "num_tool_errors": num_errors,
            "parsed_json": bool(payload),
        }

        # 1. Top-K active enrichment / hit recall (weight 0.45)
        gt_actives = {str(x).strip() for x in (ground_truth.get("true_actives") or [])}
        selected_ids = [str(x).strip() for x in (payload.get("selected_ids") or [])]
        if gt_actives:
            k_cap = int(ground_truth.get("top_k", max(len(selected_ids), 1)))
            shortlist = selected_ids[:k_cap]
            hits = sum(1 for cid in shortlist if cid in gt_actives)
            precision = hits / len(shortlist) if shortlist else 0.0
            components["top_k_enrichment"] = round(0.45 * precision, 4)
            details["top_k_hits"] = hits
            details["top_k_precision"] = round(precision, 4)

        # 2. MPO chemical constraint satisfaction (weight 0.35 when RDKit present)
        constraints = ground_truth.get("mpo_constraints") or {}
        selected_smiles = list(payload.get("selected_smiles") or [])
        mpo_active = False
        if constraints:
            mpo = _check_mpo_constraints(selected_smiles, constraints)
            details["mpo"] = mpo
            if mpo.get("rdkit_available"):
                mpo_active = True
                components["mpo_compliance"] = round(0.35 * mpo["pass_rate"], 4)

        # 3. Quantitative metric check (scaffold-CV AUC / MMP delta; weight 0.20)
        gt_metrics: Dict[str, float] = ground_truth.get("expected_metrics") or {}
        pred_metrics: Dict[str, Any] = payload.get("metrics") or {}
        if gt_metrics:
            tol = float(ground_truth.get("metric_tolerance", 0.05))
            matched = 0
            for key, target in gt_metrics.items():
                try:
                    val = float(pred_metrics[key])
                except (KeyError, TypeError, ValueError):
                    continue
                if abs(val - float(target)) <= tol:
                    matched += 1
            frac = matched / len(gt_metrics)
            components["metrics_accuracy"] = round(0.20 * frac, 4)
            details["metrics_matched"] = f"{matched}/{len(gt_metrics)}"

        # Normalize to [0, 1] scale relative to active verifiable components
        max_possible = (
            (0.45 if gt_actives else 0.0)
            + (0.35 if mpo_active else 0.0)
            + (0.20 if gt_metrics else 0.0)
        )
        raw_score = (sum(components.values()) / max_possible) if max_possible > 0 else 0.0
        total = round(max(0.0, raw_score + err_penalty), 4)
        pass_threshold = float(ground_truth.get("pass_threshold", 0.75))
        passed = bool(payload and total >= pass_threshold and num_errors <= 1)

        return VerifierResult(
            task_family=self.family,
            total_reward=total,
            passed=passed,
            components=components,
            details=details,
            tool_error_penalty=err_penalty,
            skip_judge=True,
        )
