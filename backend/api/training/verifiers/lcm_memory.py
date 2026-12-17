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

"""Family 5 RLVR verifier: Long-Horizon LCM Memory, Skills & Capability Packs.

Verifies that an agent operating on a compacted / multi-turn session:
  1. Recalls exact facts stored inside earlier `<summary id="sum_...">` nodes
     or session artifacts.
  2. Uses `search_session_history` / `load_skill` cleanly when required.
  3. Avoids redundant recomputation of already-cached expensive tools (like
     re-docking an already-docked molecule unnecessarily).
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


@register_verifier
class LCMMemoryVerifier(TaskVerifier):
    """Family 5: Long-Horizon Memory Recall, Skills & Pack Discipline."""

    family = "lcm_memory"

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

        # 1. Exact fact recall from compacted summaries / artifacts (weight 0.60)
        expected_facts: Dict[str, Any] = ground_truth.get("expected_facts") or {}
        fact_hits = 0
        for key, truth in expected_facts.items():
            pred = payload.get(key)
            if pred is None:
                continue
            if isinstance(truth, (int, float)):
                tol = float(ground_truth.get("numeric_tolerance", 0.05))
                try:
                    if abs(float(pred) - float(truth)) <= tol:
                        fact_hits += 1
                except (TypeError, ValueError):
                    pass
            else:
                if str(pred).strip().lower() == str(truth).strip().lower():
                    fact_hits += 1
        fact_rate = (fact_hits / len(expected_facts)) if expected_facts else 0.0
        components["fact_recall"] = round(0.60 * fact_rate, 4)
        details["fact_hits"] = f"{fact_hits}/{len(expected_facts)}"

        # 2. Required memory / skill tool discipline (weight 0.25)
        required_tools = set(ground_truth.get("required_tools") or ["search_session_history"])
        successful_tools = {
            tc.get("tool_name", tc.get("name", ""))
            for tc in tool_calls
            if tc.get("success", True)
        }
        req_hits = len(required_tools & successful_tools)
        req_rate = req_hits / len(required_tools) if required_tools else 1.0

        # Optional check: did the agent actually expand the target summary ID?
        target_sum_id = ground_truth.get("target_summary_id")
        expanded_target = True
        if target_sum_id:
            expanded_target = any(
                tc.get("tool_name", tc.get("name", "")) == "search_session_history"
                and tc.get("success", True)
                and str((tc.get("arguments") or {}).get("expand_id", "")) == str(target_sum_id)
                for tc in tool_calls
            )
            details["expanded_target_summary"] = expanded_target
            if not expanded_target:
                req_rate *= 0.5
        components["memory_discipline"] = round(0.25 * req_rate, 4)

        # 3. Efficiency / no redundant expensive recomputation (weight 0.15)
        forbidden_recompute = set(ground_truth.get("forbidden_recompute_tools") or [])
        recomputed = forbidden_recompute & set(tool_names)
        eff_score = 0.0 if recomputed else 1.0
        components["no_redundant_recompute"] = round(0.15 * eff_score, 4)
        details["redundant_tools_called"] = sorted(recomputed)

        total = round(max(0.0, sum(components.values()) + err_penalty), 4)
        passed = bool(
            payload
            and fact_rate >= 1.0
            and expanded_target
            and not recomputed
            and num_errors == 0
        )

        return VerifierResult(
            task_family=self.family,
            total_reward=total,
            passed=passed,
            components=components,
            details=details,
            tool_error_penalty=err_penalty,
            skip_judge=True,
        )
