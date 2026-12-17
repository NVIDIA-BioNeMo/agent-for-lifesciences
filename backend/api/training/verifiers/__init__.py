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

"""Modular programmatic RLVR verifier plugin suite (P3.2).

Every verifier computes deterministic, verifiable rewards from tool outputs,
storage artifacts, and structured final answers — never rewarding crashing tool
calls or empty `<think>`-only outputs.

Task families:
  - ``rational_edit``: Upgraded Advanced-Mode diagnosis + RDKit/SA/QED/PAINS
    + PoseBusters + Vina/GNINA affinity recovery.
  - ``paralog_selectivity``: CACHE #7 / paralog pocket substitution recall,
    consensus crystal water recall, and selectivity ranking (AUC, Spearman,
    matched-pair sign accuracy).
  - ``sar_informatics``: CPU-only SAR/MMP/DEL/MPO verification (enrichment,
    scaffold-CV AUC/BEDROC, multi-parameter constraint satisfaction).
  - ``structure_qa``: 3D crystal geometry, conserved PLIP interactions,
    electron density RSCC flags, and ESP-Sim / fragment ranking.
  - ``lcm_memory``: Long-horizon LCM Summary DAG recall (`search_session_history`
    expansion), skill/pack usage, and low-redundancy efficiency.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Type


@dataclass
class VerifierResult:
    """Standardized output returned by every RLVR task verifier."""

    task_family: str
    total_reward: float
    passed: bool
    components: Dict[str, float] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)
    tool_error_penalty: float = 0.0
    reward_gated_no_response: bool = False
    reward_gated_no_tools: bool = False
    skip_judge: bool = True

    def to_episode_reward_dict(self) -> Dict[str, Any]:
        """Bridge cleanly into AevomResourcesServer.verify() metrics shape."""
        return {
            "task_family": self.task_family,
            "tier1_reward": float(self.components.get("tier1_reward", 0.0)),
            "tier1_per_tool": {},
            "tier1_details": {"verifier": self.task_family},
            "tier2_reward": float(self.components.get("tier2_reward", 0.0)),
            "tier2_details": self.details,
            "tier3_reward": float(self.components.get("tier3_reward", self.total_reward)),
            "tier3_details": {
                "passed": self.passed,
                "components": self.components,
                **self.details,
            },
            "tool_error_penalty": float(self.tool_error_penalty),
            "pre_judge_total": float(self.total_reward),
            "reward_gated_no_tools": bool(self.reward_gated_no_tools),
            "reward_gated_no_response": bool(self.reward_gated_no_response),
            "tool_names_used": list(self.details.get("tool_names_used", [])),
            "passed": bool(self.passed),
            "skip_judge": bool(self.skip_judge),
        }


def extract_json_payload(text: str) -> Optional[Dict[str, Any]]:
    """Extract the last JSON object embedded in markdown or raw text."""
    if not text or not text.strip():
        return None
    # Prefer fenced ```json ... ``` blocks from last to first
    fenced = re.findall(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text, flags=re.IGNORECASE)
    for block in reversed(fenced):
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    # Fallback: scan balanced brace objects from the end
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    for match in reversed(list(re.finditer(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text))):
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def compute_tool_error_penalty(
    tool_calls: List[Dict[str, Any]],
    *,
    per_error: float = 0.05,
    max_penalty: float = 0.20,
) -> tuple[float, int]:
    """Compute a capped negative penalty for failed tool calls."""
    errors = sum(1 for tc in (tool_calls or []) if not tc.get("success", True))
    penalty = -min(max_penalty, errors * per_error) if errors > 0 else 0.0
    return round(penalty, 4), errors


def set_f1(predicted: set[str], truth: set[str]) -> float:
    """Case-normalized exact set F1."""
    p = {str(x).strip().upper() for x in predicted if str(x).strip()}
    t = {str(x).strip().upper() for x in truth if str(x).strip()}
    if not t:
        return 1.0 if not p else 0.0
    if not p:
        return 0.0
    inter = len(p & t)
    if inter == 0:
        return 0.0
    prec = inter / len(p)
    rec = inter / len(t)
    return 2.0 * prec * rec / (prec + rec)


class TaskVerifier(ABC):
    """Abstract base class for a verifiable RLVR task family."""

    family: str = ""

    @abstractmethod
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
        """Return a deterministic VerifierResult."""


VERIFIER_REGISTRY: Dict[str, Type[TaskVerifier]] = {}


def register_verifier(cls: Type[TaskVerifier]) -> Type[TaskVerifier]:
    if not cls.family:
        raise ValueError(f"{cls.__name__} must declare a non-empty family")
    VERIFIER_REGISTRY[cls.family] = cls
    return cls


def get_verifier(family: str) -> TaskVerifier:
    key = (family or "").strip().lower()
    if key not in VERIFIER_REGISTRY:
        available = ", ".join(sorted(VERIFIER_REGISTRY))
        raise KeyError(f"Unknown RLVR task family {family!r}. Available: {available}")
    return VERIFIER_REGISTRY[key]()


def list_verifiers() -> List[str]:
    return sorted(VERIFIER_REGISTRY.keys())


async def verify_episode_by_family(
    *,
    task_family: str,
    tool_calls: List[Dict[str, Any]],
    ground_truth: Dict[str, Any],
    response: str,
    storage: Any = None,
    preload_refs: Optional[Dict[str, str]] = None,
    rewards_config: Optional[Dict[str, Any]] = None,
    session: Any = None,
) -> VerifierResult:
    """Dispatch verification to the registered plugin for ``task_family``."""
    verifier = get_verifier(task_family)
    return await verifier.verify(
        tool_calls=tool_calls,
        ground_truth=ground_truth,
        response=response,
        storage=storage,
        preload_refs=preload_refs,
        rewards_config=rewards_config,
        session=session,
    )


# Register built-in P3.2 verifiers on package import
from api.training.verifiers.rational_edit import RationalEditVerifier  # noqa: E402,F401
from api.training.verifiers.paralog_selectivity import ParalogSelectivityVerifier  # noqa: E402,F401
from api.training.verifiers.sar_informatics import SARInformaticsVerifier  # noqa: E402,F401
from api.training.verifiers.structure_qa import StructureQAVerifier  # noqa: E402,F401
from api.training.verifiers.lcm_memory import LCMMemoryVerifier  # noqa: E402,F401

__all__ = [
    "TaskVerifier",
    "VerifierResult",
    "VERIFIER_REGISTRY",
    "register_verifier",
    "get_verifier",
    "list_verifiers",
    "verify_episode_by_family",
    "extract_json_payload",
    "compute_tool_error_penalty",
    "set_f1",
    "RationalEditVerifier",
    "ParalogSelectivityVerifier",
    "SARInformaticsVerifier",
    "StructureQAVerifier",
    "LCMMemoryVerifier",
]
