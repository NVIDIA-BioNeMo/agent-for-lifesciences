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

"""Family 2 RLVR verifier: Paralog Selectivity & Hydrated Pocket Engineering.

Aligned with CACHE #7 and `benchmarks/paralog`:
  1. Pocket substitution recall (F1 on non-conserved residues between target
     and antitarget paralogs).
  2. Consensus crystal water recall (retention of conserved bridging waters).
  3. Verifiable selectivity ranking over a compound panel (`ROC-AUC`,
     `Spearman rho`, and matched-pair sign accuracy).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from api.training.verifiers import (
    TaskVerifier,
    VerifierResult,
    compute_tool_error_penalty,
    extract_json_payload,
    register_verifier,
    set_f1,
)


def _compute_roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    """Pure-Python Mann-Whitney U ROC-AUC with average tie handling."""
    pairs = [(float(s), int(y)) for s, y in zip(scores, y_true)]
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = sum(1 for _, y in pairs if y == 0)
    if n_pos == 0 or n_neg == 0:
        return None
    pairs.sort(key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j + 1
    auc = (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _rank_vector(values: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(values), key=lambda iv: iv[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg
        i = j + 1
    return ranks


def _compute_spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) < 3 or len(x) != len(y):
        return None
    rx = _rank_vector(x)
    ry = _rank_vector(y)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return None
    return float(num / (dx * dy))


def _matched_pair_sign_accuracy(
    scores_by_id: Dict[str, float],
    matched_pairs: Sequence[Tuple[str, str]],
) -> Optional[float]:
    """Fraction of (more_selective_id, less_selective_id) pairs ordered right."""
    if not matched_pairs:
        return None
    hits = 0
    total = 0
    for hi_id, lo_id in matched_pairs:
        if hi_id in scores_by_id and lo_id in scores_by_id:
            total += 1
            if float(scores_by_id[hi_id]) > float(scores_by_id[lo_id]):
                hits += 1
    return (hits / total) if total > 0 else None


@register_verifier
class ParalogSelectivityVerifier(TaskVerifier):
    """Family 2: Paralog Selectivity & Hydrated Pocket Engineering."""

    family = "paralog_selectivity"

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

        # 1. Non-conserved pocket substitution recall (weight 0.30)
        gt_subs = set(ground_truth.get("non_conserved_residues", []))
        if gt_subs:
            pred_subs = set(payload.get("non_conserved_residues", []))
            f1_subs = set_f1(pred_subs, gt_subs)
            components["substitution_f1"] = round(0.30 * f1_subs, 4)
            details["substitution_f1_raw"] = round(f1_subs, 4)

        # 2. Consensus crystal water recall (weight 0.20)
        gt_waters = set(ground_truth.get("conserved_waters", []))
        if gt_waters:
            pred_waters = set(payload.get("conserved_waters", []))
            f1_w = set_f1(pred_waters, gt_waters)
            components["water_f1"] = round(0.20 * f1_w, 4)
            details["water_f1_raw"] = round(f1_w, 4)

        # 3. Compound selectivity ranking (weight 0.50)
        # Expect payload["selectivity_scores"] = {"cmpd_1": float, ...}
        # (higher score = more selective for target over antitarget)
        pred_scores: Dict[str, float] = {}
        raw_scores = payload.get("selectivity_scores") or payload.get("scores") or {}
        if isinstance(raw_scores, dict):
            for k, v in raw_scores.items():
                try:
                    pred_scores[str(k)] = float(v)
                except (TypeError, ValueError):
                    continue
        elif isinstance(payload.get("ranked_compounds"), list):
            ranked = payload["ranked_compounds"]
            n = len(ranked)
            for idx, cid in enumerate(ranked):
                pred_scores[str(cid)] = float(n - idx)

        gt_labels: Dict[str, int] = ground_truth.get("selective_labels") or {}
        gt_ratios: Dict[str, float] = ground_truth.get("selectivity_ratios") or {}
        gt_pairs: List[Tuple[str, str]] = [
            (str(a), str(b)) for a, b in (ground_truth.get("matched_pairs") or [])
        ]

        auc = None
        if gt_labels:
            common = [k for k in gt_labels if k in pred_scores]
            if len(common) >= 2:
                auc = _compute_roc_auc(
                    [int(gt_labels[k]) for k in common],
                    [pred_scores[k] for k in common],
                )
            details["roc_auc"] = round(auc, 4) if auc is not None else None
            # Only reward above-random discrimination (AUC > 0.50)
            auc_gain = max(0.0, ((auc or 0.5) - 0.5) / 0.5)
            components["selectivity_auc"] = round(0.30 * auc_gain, 4)

        spearman = None
        if gt_ratios:
            common = [k for k in gt_ratios if k in pred_scores]
            if len(common) >= 3:
                spearman = _compute_spearman(
                    [float(gt_ratios[k]) for k in common],
                    [pred_scores[k] for k in common],
                )
            details["spearman_rho"] = round(spearman, 4) if spearman is not None else None
            components["spearman"] = round(0.10 * max(0.0, spearman or 0.0), 4)

        pair_acc = _matched_pair_sign_accuracy(pred_scores, gt_pairs)
        if gt_pairs:
            details["matched_pair_sign_acc"] = (
                round(pair_acc, 4) if pair_acc is not None else None
            )
            components["matched_pairs"] = round(0.10 * (pair_acc or 0.0), 4)

        raw_total = sum(components.values()) + err_penalty
        total = round(max(0.0, raw_total), 4)

        min_auc = float(ground_truth.get("pass_min_auc", 0.75))
        min_f1 = float(ground_truth.get("pass_min_f1", 0.70))
        auc_ok = (not gt_labels) or (auc is not None and auc >= min_auc)
        subs_ok = (not gt_subs) or (details.get("substitution_f1_raw", 0.0) >= min_f1)
        passed = bool(payload and auc_ok and subs_ok and num_errors <= 1)

        return VerifierResult(
            task_family=self.family,
            total_reward=total,
            passed=passed,
            components=components,
            details=details,
            tool_error_penalty=err_penalty,
            skip_judge=True,
        )
